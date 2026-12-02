"""The real-time host: one robot stepped against the wall clock, serving the runtime segment.

Every physics period (1 ms for the native V1, the profile's physics.period_ns), in order:

1. handle a new mailbox command, if any, and acknowledge it;
2. take every demand record the client appended since the last step into the drive bank, each sent at its own
   time (its ``sent_mono_ns`` in plant time);
3. step the physics (unless paused), with the active gantry, disturbances and prescribed pose;
4. publish feedback (the drive feedback as the master holds it, the latest raw IMU samples, lateness); every
   ``truth_every`` steps (and after a command) the truth; heartbeat.

Pacing is to ``CLOCK_MONOTONIC``: the host sleeps until each step's deadline. A step that starts more than a
period late counts as late and the schedule restarts from now (plant time never jumps). ``keeping_up`` is
true while no step in the last second was late. Plant time maps to ``CLOCK_MONOTONIC`` through the schedule, not
through the moment a record happens to be written: a step's feedback is stamped with its end's deadline, so the
host's own compute jitter reaches neither the arrival times of the client's demands nor the IMU stamps the client
derives from the record.

Session: the client attaches by writing demands that carry the segment's ``session_id``. A DETACH command ends
the session (:meth:`RuntimeHost.run` returns :data:`EXIT_DETACHED`), as do demands older than
``client_timeout_ns`` once attached (:data:`EXIT_CLIENT_LOST`); the segment's state becomes ended, and Controls'
bank ends its side when this host's heartbeat stops. :meth:`RuntimeHost.new_session` then serves the next client
on a new segment at the same path, the robot back in its start state, without recompiling the step. Until its
client attaches, a session holds the robot in its start pose (the profile's ``poses.start`` unless ``pose`` names
another), so the session starts when the client does, as a plant started with its client would: a robot left
hanging with idle drives between clients would sag to its rest pose first.

A suspended session hangs the robot from the lab gantry, its soles ``SUSPENDED_LIFT_M`` above the ground: one cable
from an anchor overhead to a spreader bar over the harness hook on the torso (the profile's ``support``), a strap from
each end of the bar to a shoulder, carrying the robot's weight at its full-weight stretch, so the waist carries the hanging legs as on the lab's gantry. It is turned about the hook to
rest with its centre of mass below it, and a swing dies away over several periods (``support.swing_damping_ratio``). A reset to a named pose puts
the robot back at that height; every reset rehangs the cable where the robot then is. A rope requested after a pose
write is checked at once and hung after the next step, since body poses update only in a step. The descriptor's
``support`` is the support the session started in.

A disabled drive is back-driven through its gearbox: while a 1:1 drive's law is DISABLED, its joint's Coulomb
friction is the family's ``backdrive_torque`` (the joint's own friction when the family has none) instead of the
enabled-drive friction, as in Controls' MuJoCo plant (the ankle joints keep theirs: the cranks have no joint-space
figure). The friction is written when a drive turns on or off, not every step.

With ``scene`` (:class:`~humanoid_sim.world.boxes.StaticBoxes`) the robot stands among static boxes, a room's walls
and furniture, starting at the scene's spawn point (the world origin); the descriptor's ``scene`` names the file,
its digest and the spawn point, so the client can map the truth's world frame to the scene's. With ``collision``
(:class:`~humanoid_sim.world.hulls.StaticHulls`) the robot collides with the room's convex pieces instead, and the
boxes stay for rays and drawing; the descriptor's ``collision`` names that file. A spawn point inside a collision
shape is refused.

With ``terrain`` (a :class:`~humanoid_sim.world.terrain_io.Terrain`, or the Isaac Lab ``TerrainImporterCfg`` that
training builds with ``heightfield_terrain_cfg``) the ground is that heightfield instead of the flat plane, built the
way training builds it. The robot starts at the origin of the terrain's first tile (the descriptor's ``terrain``
gives that point, the world frame of the truth), and every named pose puts it on the ground under its feet: the
upright base at the height where the soles, and every other collision shape, just clear the surface under them
(:func:`~humanoid_sim.world.terrain_io.rest_base_height`), a suspended session that far plus its lift. Not with a
``scene`` (its boxes stand on the flat ground) or a ``gantry`` (the crane is placed in the room's frame).

With ``objects`` (:class:`~humanoid_sim.world.objects.WorldObjects`) bodies move along scripted paths and free bodies
stand to be pushed; RESET starts the paths again and puts the free bodies back. The descriptor's ``objects`` lists
them.

With ``gantry`` (:class:`~humanoid_sim.world.trolley.GantryRig`, in world coordinates) a crane stands over the
scene: MOVE_GANTRY commands its bridge, trolley and hoist, a hoist rope (SET_SUPPORT ``hoist``) hangs from its hook,
and the truth reports where it is. The descriptor's ``gantry`` gives its geometry and limits.

IMU sample times (``sample_ns``, ``stamp_ns``) are plant time; the feedback region's ``sim_time_ns`` and
``written_mono_ns`` map them to the host clock.

The feedback is what the robot's master reads, not the plant's exact state: each drive's reading is reported as
the drive reports it (whole encoder counts, the motor encoder's velocity, torque noise), held between the master's
samples (3.0 to 7.5 ms apart) and published 2.24 ms after a sample, as in training (:class:`_MeasuredFeedback`).
Each demand's arrival is moved by the profile's measured command jitter. A RESET keeps the IMU's bias; a session's
start draws it.
"""

from __future__ import annotations

import math
import signal
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from humanoid_sim.devices.demand import LAW_FREEZE, DriveDemand
from humanoid_sim.devices.feedback import DriveFeedback
from humanoid_sim.runtime.abi import plant_abi as abi
from humanoid_sim.runtime.trajectory import IMU_RECORD, ImuWriter, TrajectoryWriter
from humanoid_sim.timing.arrival import command_arrival_ns, command_jitter_ns
from humanoid_sim.timing.clock import NS_PER_S
from humanoid_sim.world.boxes import StaticBoxes
from humanoid_sim.world.harness import resolve_harness
from humanoid_sim.world.hulls import StaticHulls
from humanoid_sim.world.objects import WorldObjects
from humanoid_sim.world.room import Room
from humanoid_sim.world.supports import GRAVITY_M_S2, NONE, _quat_rotate, level_under
from humanoid_sim.world.terrain_io import Terrain, as_terrain, rest_base_height
from humanoid_sim.world.trolley import GantryRig

EXIT_DONE = 0  # max steps or a stop request
EXIT_CLIENT_LOST = 3
EXIT_DETACHED = 4


KEEPING_UP_WINDOW_NS = NS_PER_S
SPIN_NS = 100_000  # sleep until this close to a deadline, then spin
SUSPENDED_LIFT_M = 0.3  # a suspended robot's soles above the ground

# What the runtime does not model (published in the descriptor).
FIDELITY_GAPS = [
    "drive current-loop dynamics and backlash absent; the output current limit and the winding I2t limit are "
    "modeled, unverified, and off unless the profile's devices.current enables them",
    "upper-body passive joint parameters (waist, shoulders, elbows) are description values, not identified",
    "IMU errors from the rig's model: white noise, turn-on bias (drawn at a session's start and kept through RESET), "
    "Gauss-Markov drift (SET_FIDELITY ideal turns them off) and, where the profile has one, the chip's rotation in "
    "its mount (devices.imu_mount; modeled from one at-rest capture, unconfirmed)",
    "drive delay is each family's fixed figure (actuators.yaml drive_delay_s) and, where the profile has one, the "
    "command path's uniform jitter (devices.command_path.jitter_ns); not measured per family",
    "drive feedback is the plant's drive-frame state after each physics step with the applied and demanded torque of "
    "that step; where the profile has the measurements (devices.encoders, devices.feedback_*; the V1 has them, the "
    "G1 does not) it is reported in whole encoder counts, velocity in whole motor-encoder increments per sample "
    "(0x34CA; its noise unmeasured, none added) and torque with noise, held between "
    "samples (3.0-7.5 ms apart, drawn independently: no lag-1 correlation) and published 2.24 ms after a sample "
    "(its median, no spread). No position offset; the position's one-count jitter is left to Controls' fake drive",
]


def fidelity_gaps(models: dict) -> list[str]:
    """The runtime's gaps for drives with these models: :data:`FIDELITY_GAPS` and the families whose delay the
    description does not record."""
    unmeasured = sorted({m.family for m in models.values() if not m.delay_measured})
    if not unmeasured:
        return list(FIDELITY_GAPS)
    return FIDELITY_GAPS + [f"drive delay unmeasured for {', '.join(unmeasured)}: their demands act when the bus "
                            "delivers them"]


class _DemandIntake:
    """The client's demands into the drive bank. A record's fields are packed into one pinned host buffer and
    copied to the device in one transfer; unpacking and queueing run there, as a CUDA graph on CUDA (otherwise a
    new demand every bus cycle costs more than the physics). Each drive's arrival time travels in the same
    buffer."""

    FIELDS = ("law", "target_position_rad", "target_velocity_rad_s", "feedforward_torque_nm", "stiffness_nm_per_rad",
              "damping_nm_s_per_rad", "torque_limit_nm")

    def __init__(self, plant, num_drives: int, device: torch.device, *, cuda_graph: bool, compile: bool,
                 warmup: int = 3):
        self.plant, self.n = plant, num_drives
        cuda = device.type == "cuda"
        # One host buffer per record a step can take: a buffer is written again only after the step's feedback
        # came back, and by then its copy, queued before, is done.
        self.hosts = torch.zeros(abi.DEMAND_RING, (len(self.FIELDS) + 1) * num_drives, dtype=torch.float64,
                                 pin_memory=cuda)
        self.hosts_np = self.hosts.numpy()
        self._next = 0
        self.dev = torch.zeros_like(self.hosts[0], device=device)
        self._submit = torch.compile(self._unpack_and_submit, dynamic=False) if compile else self._unpack_and_submit
        self.graph = None
        if cuda_graph:  # the warm-up queues disabled demands: reset the plant afterwards
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(warmup):
                    self._submit()
            torch.cuda.current_stream().wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self._submit()

    def _unpack_and_submit(self) -> None:
        f = self.dev[:-self.n].view(len(self.FIELDS), 1, self.n)
        dt = self.plant.cfg.dtype
        law = f[0].to(torch.int16)  # u1 on the wire: 0 to 255
        law = torch.where(law <= LAW_FREEZE, law, torch.zeros_like(law)).to(torch.int8)  # unknown: DISABLED
        demand = DriveDemand(law=law, target_position_rad=f[1].to(dt), target_velocity_rad_s=f[2].to(dt),
                             feedforward_torque_nm=f[3].to(dt), stiffness_nm_per_rad=f[4].to(dt),
                             damping_nm_s_per_rad=f[5].to(dt), torque_limit_nm=f[6].to(dt))
        self.plant.submit(demand, self.dev[-self.n:].view(torch.int64).view(1, self.n))

    def __call__(self, drive: np.ndarray, arrival_ns: np.ndarray) -> None:
        """Queue the record's per-drive demands (``drive``: the first ``num_drives`` entries), drive ``d``'s from
        ``arrival_ns[d]``."""
        n, slot = self.n, self._next
        self._next = (slot + 1) % abi.DEMAND_RING
        host = self.hosts_np[slot]
        for k, name in enumerate(self.FIELDS):
            host[k * n:(k + 1) * n] = drive[name]
        host[-n:].view(np.int64)[:] = arrival_ns
        self.dev.copy_(self.hosts[slot], non_blocking=True)
        if self.graph is not None:
            self.graph.replay()
        else:
            self._submit()


def _queue_capacity(max_delay_ns: int, bus_period_ns: int, period_ns: int) -> int:
    """Pending demand records per drive bank: every bus cycle's record stays queued until it has arrived on every
    drive, up to the longest delay (with its jitter) after a send that can fall a step late."""
    return math.ceil((max_delay_ns + 2 * period_ns) / bus_period_ns) + 1


class _MeasuredFeedback:
    """The drive feedback as the master reads it, from the plant's exact drive-frame state: reported by the drive
    (:class:`~humanoid_sim.devices.reporting.DriveReporting`: whole encoder counts, the motor encoder's velocity, the
    measured torque noise) and held between the master's samples, each visible after the publish delay
    (:class:`~humanoid_sim.devices.sampling.FeedbackSampler`). They are the training plant's models on the same
    profile measurements; the position's one-count jitter stays with Controls' fake drive, which adds its own to
    what it is given (counts it receives are whole counts, which it rounds to themselves). A robot whose profile has
    no ``devices.encoders`` or ``devices.feedback_sampling`` gets the plant's exact state for that part. On CUDA both
    run as one captured graph with their generators registered, so the step costs a launch."""

    def __init__(self, desc, drives: list[str], profile: dict, device: torch.device, dtype: torch.dtype, *,
                 seed: int, cuda_graph: bool):
        from humanoid_sim.devices.reporting import DriveReporting
        from humanoid_sim.devices.sampling import FeedbackSampler

        self.reporting = None
        if profile["devices"].get("encoders"):
            self.reporting = DriveReporting.for_drives(desc, drives, profile, device=device, dtype=dtype, seed=seed + 2,
                                                       jitter=False)
        self.sampler = FeedbackSampler.for_robot(desc, profile, 1, len(drives), device=device, dtype=dtype,
                                                 seed=seed + 3)
        self.active = self.reporting is not None or self.sampler is not None
        self._env = torch.zeros(1, dtype=torch.long, device=device)
        self.graph = None
        if not (self.active and cuda_graph):
            return
        z = torch.zeros(1, len(drives), dtype=dtype, device=device)
        self._in = DriveFeedback(z.clone(), z.clone(), z.clone(), z.clone())
        self._t = torch.zeros((), dtype=torch.int64, device=device)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self._apply(self._t, self._in)
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        for gen in self._generators():
            self.graph.register_generator_state(gen)
        with torch.cuda.graph(self.graph):
            self._out = self._apply(self._t, self._in)
        self.reset()

    def _generators(self) -> list[torch.Generator]:
        return [m.generator for m in (self.reporting, self.sampler) if m is not None]

    def _apply(self, t_ns, fb: DriveFeedback) -> DriveFeedback:
        if self.reporting is not None:
            fb = self.reporting.report(fb)
        return fb if self.sampler is None else self.sampler.step(t_ns, fb)

    def reset(self) -> None:
        """Forget the held samples: the next reading takes a fresh one."""
        if self.sampler is not None:
            self.sampler.reset(self._env)

    def __call__(self, t_ns: int, fb: DriveFeedback) -> DriveFeedback:
        """What the master reads at plant time ``t_ns`` of the plant's ``fb`` ``[1, D]`` (a repeated call at the same
        time returns the same sample, with its noise drawn again)."""
        if not self.active:
            return fb
        if self.graph is None:
            return self._apply(t_ns, fb)
        for name in ("position_rad", "velocity_rad_s", "applied_torque_nm", "demanded_torque_nm"):
            getattr(self._in, name).copy_(getattr(fb, name))
        self._t.fill_(t_ns)
        self.graph.replay()
        return self._out


class _FeedbackPacket:
    """The whole feedback transfer, packed on the device: the master's reading of the drives (:class:`_MeasuredFeedback`
    on the plant's drive-frame state), the IMUs' latest samples and their integer fields (and the extra IMUs being
    recorded) as one float64 vector, the integers travelling bit-for-bit. On CUDA the reading and the packing run as
    one captured graph over the plant's and the IMUs' buffers, which persist across steps (updated in place), with
    the reading's generators registered, so the step costs a launch."""

    def __init__(self, sim, measured: _MeasuredFeedback, *, cuda_graph: bool, extra_imus: list[str] = ()):
        self.sim, self.measured, self.extra_imus = sim, measured, list(extra_imus)
        self._t = torch.zeros((), dtype=torch.int64, device=sim.plant.cfg.device)
        self.graph = None
        if not cuda_graph:
            return
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self._pack(self._t)
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        for gen in measured._generators():
            self.graph.register_generator_state(gen)
        with torch.cuda.graph(self.graph):
            self._out = self._pack(self._t)
        measured.reset()

    def _pack(self, t_ns) -> torch.Tensor:
        sim = self.sim
        fb = self.measured._apply(t_ns, sim.feedback)
        imu = sim.imu.samples
        ints = torch.cat([imu.seq[0], imu.sample_ns[0], imu.stamp_ns[0], imu.count[:1]]).view(torch.float64)
        flat = torch.cat([fb.position_rad[0], fb.velocity_rad_s[0], fb.applied_torque_nm[0],
                          fb.demanded_torque_nm[0], imu.gyro[0].reshape(-1), imu.specific_force[0].reshape(-1),
                          ]).to(torch.float64)
        extra = []
        for name in self.extra_imus:
            s = sim.extra_imus[name].samples
            extra_ints = torch.cat([s.seq[0], s.sample_ns[0], s.stamp_ns[0], s.count[:1]]).view(torch.float64)
            extra += [torch.cat([s.gyro[0].reshape(-1), s.specific_force[0].reshape(-1)]).to(torch.float64), extra_ints]
        return torch.cat([flat, ints, *extra])

    def __call__(self, t_ns: int) -> torch.Tensor:
        """What the master reads at plant time ``t_ns``, packed (the vector is the same buffer every call on CUDA: copy
        it out before the next one)."""
        self._t.fill_(t_ns)
        if self.graph is None:
            return self._pack(self._t)
        self.sim.feedback  # after a state write without a step, converts the new state into the buffers the graph reads
        self.graph.replay()
        return self._out


@dataclass
class _Disturbance:
    body_id: int
    force: torch.Tensor  # [1, 1, 3] world
    torque: torch.Tensor
    end_ns: int


def _imu_block(imu) -> dict:
    """What a client needs of an IMU model: which device, where it sits, how its samples arrive and its errors.
    ``noise`` declares the model's errors (``SET_FIDELITY`` ``ideal`` turns them off): ``ideal`` when the model has
    none, else its ``noise_basis`` (``modeled`` or ``measured``) with the figures; the model's ``source`` says where
    they come from (the descriptor is size-limited). The bias is a first-order Gauss-Markov process with the bias
    instability as its stationary sigma and ``bias_correlation_time_ns``; there is no random-walk term."""
    figures = {"gyro_noise_density_rad_s_sqrt_hz": imu.gyro_noise_density_rad_s_sqrt_hz,
               "accel_noise_density_m_s2_sqrt_hz": imu.accel_noise_density_m_s2_sqrt_hz,
               "gyro_turn_on_bias_rad_s": imu.gyro_turn_on_bias_rad_s,
               "accel_turn_on_bias_m_s2": imu.accel_turn_on_bias_m_s2,
               "gyro_bias_instability_rad_s": imu.gyro_bias_instability_rad_s,
               "accel_bias_instability_m_s2": imu.accel_bias_instability_m_s2,
               "bias_correlation_time_ns": imu.bias_correlation_time_ns}
    ideal = not any(v for k, v in figures.items() if k != "bias_correlation_time_ns")
    return {"model": imu.model, "product": imu.product, "frame": imu.frame,
            "sample_period_ns": imu.sample_period_ns, "burst_period_ns": list(imu.burst_period_ns),
            "in_burst_spacing_ns": imu.in_burst_spacing_ns,
            "noise": {"kind": "ideal" if ideal else imu.noise_basis, "bias_model": "gauss_markov", **figures}}


def imu_descriptor(desc) -> dict:
    """The descriptor's ``imu``: the link ``imu_joint`` mounts the body IMU on, and the rig's IMU (see
    :func:`_imu_block`), so a client can tell which device it reads."""
    from humanoid_sim.sensors import rigs

    return {"parent": desc.imu_mount()[0], **_imu_block(rigs.imu(desc))}


def extra_imu_descriptors(desc, extra_rig: str | None) -> dict:
    """The descriptor's ``extra_imus``: each IMU of the extra rig other than the body IMU, by rig name, with its
    ``mount`` (the body the physics keeps its frame on, and the frame's pose in it, a rigid mount)."""
    if not extra_rig:
        return {}
    from humanoid_sim.sensors import rigs
    from humanoid_sim.sensors.geometry import Mount

    out = {}
    for name, sensor in rigs.load(desc.robot, desc, extra_rig).sensors.items():
        if sensor.kind == "imu" and name != "imu":
            mount = Mount.from_description(desc, sensor.frame)
            out[name] = {**_imu_block(sensor), "mount": {
                "body": mount.link, "translation_m": list(mount.translation_m),
                "rotation": [list(row) for row in mount.rotation]}}
    return out


def imu_samples(gyro: np.ndarray, accel: np.ndarray, ints: np.ndarray, h: int) -> np.ndarray:
    """The delivered samples of one IMU from its feedback transfer (``gyro``, ``accel`` ``[h, 3]``; ``ints``: ``seq``,
    ``sample_ns``, ``stamp_ns`` of ``h`` slots, then the count), newest first, valid slots only."""
    valid = min(int(ints[3 * h]), h)
    out = np.zeros(valid, IMU_RECORD)
    out["seq"], out["sample_ns"], out["stamp_ns"] = ints[:valid], ints[h:h + valid], ints[2 * h:2 * h + valid]
    out["gyro_rad_s"], out["specific_force_m_s2"] = gyro[:valid], accel[:valid]
    return out


class RuntimeHost:
    def __init__(self, segment: str | Path, usd: Path, *, device: str = "cuda:0", robot: str = "ethrc_v1",
                 solver: str | None = None, support: str = "suspended", pose: str | None = None,
                 bus_period_ns: int | None = None,
                 client_timeout_ns: int = 500_000_000,
                 seed: int = 0, sim_revision: str = "unknown", truth_every: int = 5, compile: bool = True,
                 scene: StaticBoxes | None = None, gantry: GantryRig | None = None,
                 objects: WorldObjects | None = None, trajectory: str | Path | None = None, extra_rig: str | None = None,
                 terrain: Terrain | object | None = None, collision: StaticHulls | None = None,
                 room: Room | None = None):
        from humanoid_sim.devices.models import drive_models
        from humanoid_sim.model.asset import asset_meta, load_profile
        from humanoid_sim.model.description import Description
        from humanoid_sim.model.poses import POSES, STANDING_CLEARANCE_M, initial_pose, start_pose
        from humanoid_sim.sim import SimCore

        if support not in ("suspended", "free"):
            raise ValueError(f"support {support!r}: start suspended or free (hang a gantry by command)")
        # A room gives the scene, collision and crane (placed at its spawn point), and the spawn's yaw and pose.
        if room is not None and (scene is not room.boxes or collision is not room.hulls or gantry is not room.gantry):
            raise ValueError("with a room, the scene, collision and gantry are the room's")
        self.room = room
        self._support_cfg = load_profile(robot)["support"]
        # The ropes' attachment: the description's gantry attachment links, else the profile's harness.
        self._harness = resolve_harness(Description.load(robot), self._support_cfg["harness"])
        if support == "suspended" and self._harness is None:
            raise ValueError(f"{robot}: its description has no gantry attachment links and its profile names no "
                             "support.harness to suspend it by")
        if self._harness is not None and self._harness.num_points > abi.MAX_STRAPS:
            raise ValueError(f"{robot}: {self._harness.num_points} gantry attachment points, but the plant ABI "
                             f"carries {abi.MAX_STRAPS} straps")
        # What the robot collides with: the convex pieces when given, else the boxes.
        colliders = collision if collision is not None else scene
        if colliders is not None and colliders.clearance_m() == 0.0:
            shape = "box" if collision is None else "convex piece"
            raise ValueError(f"spawn point {colliders.spawn_m} is inside a {shape} of {colliders.file}: the robot "
                             "starts there")
        terrain = as_terrain(terrain)
        if terrain is not None and (scene is not None or collision is not None or gantry is not None or
                                    room is not None):
            raise ValueError("a terrain replaces the flat ground that a scene's boxes and a gantry crane stand on: "
                             "no room, scene, collision or gantry with it")
        self.scene = scene
        self.collision = collision
        self.terrain = terrain
        self.objects = objects
        self.support = support
        meta = asset_meta(usd)
        if pose is not None and pose not in POSES:
            raise ValueError(f"pose {pose!r}: one of {POSES}")
        profile = load_profile(robot)
        if bus_period_ns is None:  # the robot's bus cycle: the description's, else the profile's default
            bus_period_ns = Description.load(robot).control_period_ns() or int(profile["runtime"]["bus_period_ns"])
        self._jitter_ns = command_jitter_ns(profile)  # each demand's arrival is moved by a uniform draw in ±this
        # The session's pose: the one asked for, else the room's spawn point's, else the profile's.
        self.start_pose = pose or (room.spawn.pose if room is not None else None) or start_pose(profile)
        # The named poses for RESET {"pose": ...}: joint positions (description order) and the upright base height
        # at which the soles touch the ground. Every session starts in start_pose.
        self._poses = {name: initial_pose(usd, robot, name) for name in POSES}
        height = self._poses[self.start_pose][1] + STANDING_CLEARANCE_M + self._lift_m()
        cuda = str(device).startswith("cuda")
        models = drive_models(Description.load(robot))
        self.sim = SimCore(usd, device=device, robot=robot, solver=solver,
                           base_height_m=height, imu=True, contacts=True, seed=seed, cuda_graph=cuda,
                           compile=compile and cuda, imu_history=abi.IMU_SAMPLES, scene=scene, collision=collision,
                           objects=objects,
                           extra_rig=extra_rig, terrain=terrain,
                           queue_capacity=_queue_capacity(max(m.drive_delay_ns for m in models.values()) + self._jitter_ns,
                                                          bus_period_ns,
                                                          int(profile["physics"]["period_ns"])))
        self.device = torch.device(device)
        self.ground = self.sim.ground
        # Where sessions start: the origin of the terrain's first tile, else the world origin. A named pose is put
        # down on the ground there; the robot's collision shapes in each pose are kept to find that height anywhere.
        self._spawn = (0.0, 0.0) if self.ground is None else tuple(float(v) for v in self.sim.env_origins[0, :2])
        self._spawn_yaw = 0.0 if room is None else room.spawn.yaw_rad  # the robot faces the room's spawn heading
        self._pose_shapes = {} if self.ground is None else self._terrain_pose_shapes(usd, robot)
        self.rig = gantry
        self.trolley = None if gantry is None else self.sim.gantry.mount(gantry)
        self._intake = _DemandIntake(self.sim.plant, len(self.sim.plant.map.drive_names), self.device,
                                     cuda_graph=cuda, compile=compile and cuda)
        self._measured = _MeasuredFeedback(self.sim.desc, self.sim.plant.map.drive_names, self.sim.profile,
                                           self.device, self.sim.plant.cfg.dtype, seed=seed, cuda_graph=False)
        self._packet = _FeedbackPacket(self.sim, self._measured, cuda_graph=cuda,
                                       extra_imus=list(self.sim.extra_imus) if trajectory is not None else [])
        self.desc = self.sim.desc
        self.robot = self.sim.backend.robot
        self.period_ns = self.sim.period_ns
        self.drives = self.sim.plant.map.drive_names
        self.drive_models = {name: models[name] for name in self.drives}
        # Each drive applies a bus cycle's demand its model's delay after the bus delivered it.
        self._drive_delays_ns = np.array([m.drive_delay_ns for m in self.drive_models.values()], dtype=np.int64)
        self._arrival_delays = torch.from_numpy(self._drive_delays_ns)
        self._no_latency = torch.zeros(1, len(self.drives), dtype=torch.int64)  # the client's own path is Controls'
        self._jitter_generator = torch.Generator().manual_seed(seed + 4)
        self.joints = list(self.desc.joints)
        self.client_timeout_ns = client_timeout_ns
        if trajectory is not None and truth_every != 1:
            raise ValueError("a trajectory records the truth of every step: truth_every must be 1")
        self._extra_rig = extra_rig
        self.truth_every = truth_every
        self._soles = self._sole_geometry(meta["sole_boxes"])
        contacts = self.sim.backend.contacts
        names = [n.rsplit("/", 1)[-1] for n in contacts.sensor_names]
        self._sole_contacts = torch.tensor([names.index(s["body"]) for s in self._soles], device=self.device)
        self._mass = self.robot.data.body_mass.torch[0]
        # The truth's sole terms for both plates in one batch: each plate's corners (0-7), bottom-face corners
        # (8-11) and axes (12-14) in its body's frame, turned into the world by one rotation per publish.
        self._sole_ids = torch.tensor([s["id"] for s in self._soles], device=self.device)
        self._sole_points = torch.stack([torch.cat([s["corners"], s["face"], s["axes"]]) for s in self._soles])
        self._sole_half = torch.stack([s["half"] for s in self._soles])
        self._drive_off: np.ndarray | None = None
        # Device-to-host copies: into pinned buffers, waited for on a blocking event (the host thread sleeps
        # instead of spinning while the GPU finishes: it shares the machine with Controls).
        self._pinned: dict[str, torch.Tensor] = {}
        self._copied = torch.cuda.Event(blocking=True) if self.device.type == "cuda" else None
        self._segment_args = dict(
            path=segment, robot_id=robot, description_digest=self.desc.digest, sim_revision=sim_revision,
            num_drives=len(self.drives), num_joints=len(self.joints), physics_period_ns=self.period_ns,
            bus_period_ns=bus_period_ns, descriptor=self._descriptor(support), ready=False)
        self.trajectory = None if trajectory is None else TrajectoryWriter(
            trajectory, robot=robot, description_digest=self.desc.digest, joints=self.joints,
            period_ns=self.period_ns, base_frame=self.robot.body_names[0],
            scene=self._segment_args["descriptor"].get("scene"), gantry=self._segment_args["descriptor"].get("gantry"),
            terrain=self._segment_args["descriptor"].get("terrain"), room=self._segment_args["descriptor"].get("room"))
        self.imu_log = None
        self.extra_imu_logs: dict[str, ImuWriter] = {}
        if self.trajectory is not None:
            descriptor = self._segment_args["descriptor"]
            self.imu_log = ImuWriter(f"{trajectory}.imu", self.trajectory.header, descriptor["imu"])
            self.extra_imu_logs = {name: ImuWriter(f"{trajectory}.{name}.imu", self.trajectory.header, block)
                                   for name, block in descriptor["extra_imus"].items()}
        self.seg = None
        self._deadline_ns: int | None = None  # the step's scheduled start while run() paces it
        self._reading = np.zeros((2, len(self.drives)))  # the last published drive position and velocity
        self._faults: dict[tuple[str, int | None], tuple[int | None, object]] = {}
        self._disturbances: list[_Disturbance] = []
        self._joint_torques: dict[int, tuple[float, float, int | None]] = {}  # joint -> (Nm, Hz, end ns)
        self._joint_torque_active = False
        self._stop = False
        self._poses_stale = False  # the pose was written since the last step: body poses are the old ones
        self._rope_due: Callable[[], None] | None = None  # a checked rope, hung after the next step
        self._harness_hung = False  # the rope hung or due is the harness cable
        self._warm_up()
        self._open_session()

    def _open_session(self) -> None:
        """A new segment (new session id) at the path, published before it is marked ready."""
        self.seg = abi.Segment.create(**self._segment_args)
        self.session_id = self.seg.session_id
        self.step_count = 0
        self.late_steps = 0
        self._last_late_ns = -KEEPING_UP_WINDOW_NS
        self._paced_steps = self._cost_ns_total = self._cost_ns_max = self.overrun_steps = 0
        self.paused = False
        self.attached = False
        self.detached = False
        self._client_mono_ns = 0
        self._demand_seq = 0
        self._demands_taken = 0
        self._demand_overruns = 0
        self._command_seq = 0
        # Held until the client attaches.
        self._prescribed: tuple[torch.Tensor, torch.Tensor | None] | None = self._named_pose(self.start_pose)
        self._write_pose(*self._prescribed)
        self.sim.reset_objects()
        if self.support == "suspended":
            self._hang_harness(level=True)
        self._set_drives_off(np.ones(len(self.drives), dtype=bool))  # no client, no demands
        self._truth_due = True
        self._publish()
        self.seg.mark_ready()

    def new_session(self) -> None:
        """End the current session and serve the next client: the robot back in its start pose with the drives
        idle, gantry, disturbances, faults and pause cleared, on a new segment at the same path. Plant time runs
        on."""
        self.seg.end()
        self.seg.close()
        for key in list(self._faults):
            self._clear_fault(key)
        self._release_rope()
        if self.trolley is not None:
            self.trolley.place(torch.tensor([0], device=self.device), torch.tensor(self.rig.home_m))
        for imu in self._imus():
            imu.set_noise(True)
        self._reset({"pose": self.start_pose}, power_on=True)  # a new session: the IMU's power is cycled
        self._open_session()

    def _imus(self) -> list:
        """The body IMU's delivery and the extra rig's, which reset and change fidelity together."""
        return [self.sim.imu, *self.sim.extra_imus.values()]

    def _warm_up(self, steps: int = 3) -> None:
        """Step a few times and put the state back: the first steps compile kernels (seconds on a CPU), which must
        not happen while a client watches the heartbeat. The harness cable hangs for the later steps, so the rope's
        force path compiles too."""
        r = self.robot
        q, qd = self.sim.joint_state()
        q, qd = q.clone(), qd.clone()
        root, vel = r.data.root_link_pose_w.torch.clone(), r.data.root_link_vel_w.torch.clone()
        for i in range(steps):
            self.sim.step()
            if i == 0 and self._harness is not None:
                self._harness_cable(dry_run=False)
        self.sim.gantry.release(torch.tensor([0], device=self.device))
        if self.trolley is not None:
            self.trolley.place(torch.tensor([0], device=self.device), torch.tensor(self.rig.home_m))
        r.write_root_pose_to_sim_index(root_pose=root)
        r.write_root_velocity_to_sim_index(root_velocity=vel)
        self.sim.write_joint_state(q, qd)
        env = torch.tensor([0], device=self.device)
        self.sim.plant.reset(env)  # plant time keeps running: the IMU's sample clock depends on it
        self._drive_off = None  # every drive off until the next demand
        self._measured.reset()
        for imu in self._imus():
            imu.reset(env, self.sim.t_ns, keep_seq=True)  # the host's start powers the IMU on: its bias is drawn

    # -- descriptor and geometry ------------------------------------------------------------------

    def _descriptor(self, support: str) -> dict:
        self._extra_imu_blocks = extra_imu_descriptors(self.desc, self._extra_rig)
        return {
            "robot": self.desc.robot, "drives": self.drives, "joints": self.joints, "support": support,
            "bodies": list(self.robot.body_names),
            "harness": None if self._harness is None else self._harness.describe(),
            "description": self.desc.identity(),
            "physics": {"engine": f"isaaclab/{self.sim.solver}", "period_ns": self.period_ns,
                        "integrator": self.sim.integrator},
            "timing": {"late_after_ns": self.period_ns, "keeping_up_window_ns": KEEPING_UP_WINDOW_NS,
                       "late": "a step that starts more than late_after_ns after its deadline; the feedback's "
                               "late_steps counts them and keeping_up is 1 while none was late in the window"},
            "units": {"drive": "physical drive-output frame (crank angle for ankle cranks), SI",
                      "joint": "URDF joint coordinates", "imu": "sensor frame, rad/s and m/s^2 (specific force)",
                      "time": "sim_time_ns and IMU stamps are plant time; *_mono_ns is CLOCK_MONOTONIC"},
            "imu": imu_descriptor(self.desc),
            "extra_imus": self._extra_imu_blocks,
            "soles": [s["body"] for s in self._soles],
            "commands": {str(k): v for k, v in abi.COMMANDS.items()}, "faults": list(abi.FAULTS),
            "drive_models": self._drive_model_table(),
            "fidelity_gaps": fidelity_gaps(self.drive_models),
            "scene": None if self.scene is None else self.scene.describe(),
            "collision": None if self.collision is None else self.collision.describe(),
            "terrain": self._terrain_descriptor(),
            "objects": None if not self.objects else self.objects.describe(),
            "gantry": None if self.rig is None else self.rig.describe(),
            "room": None if self.room is None else self.room.describe(),
        }

    def _terrain_descriptor(self) -> dict | None:
        """Null on the flat ground; else the terrain (:meth:`Terrain.describe`), where the robot starts (``spawn_m``,
        x y z of the first tile's origin in the world frame) and the surface's extent (``extent_m``)."""
        if self.terrain is None:
            return None
        return self.terrain.describe() | {"spawn_m": [float(v) for v in self.sim.env_origins[0]],
                                          "extent_m": self.ground.describe()}

    def _drive_model_table(self) -> list[dict]:
        """Each drive model with the drives it is, for the descriptor."""
        table: dict[str, dict] = {}
        for name, model in self.drive_models.items():
            table.setdefault(model.family, model.describe() | {"drives": []})["drives"].append(name)
        return list(table.values())

    def _sole_geometry(self, boxes: list[dict]) -> list[dict]:
        """Each sole plate in its body's frame: corners, bottom-face corners, axes and half extents."""
        signs = torch.tensor([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=torch.float32)
        face = torch.tensor([[x, y, -1] for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))], dtype=torch.float32)
        out = []
        for side in ("l", "r"):
            box = next(b for b in boxes if b["side"] == side)
            center, half = torch.tensor(box["center"]), torch.tensor(box["half_extents"])
            rotation = torch.tensor(box["rotation"], dtype=torch.float32)
            out.append({"body": box["body"], "id": self.robot.body_names.index(box["body"]),
                        "corners": (center + (signs * half) @ rotation.T).to(self.device, torch.float32),
                        "face": (center + (face * half) @ rotation.T).to(self.device, torch.float32),
                        "axes": rotation.T.contiguous().to(self.device),  # rows: the plate's x, y, z axes
                        "half": half.to(self.device, torch.float32)})
        return out

    def _lowest_sole_z(self) -> float:
        pose = self.robot.data.body_link_pose_w.torch[0]
        lowest = [(pose[s["id"], :3] + _quat_rotate(pose[s["id"], 3:].expand(8, 4), s["corners"]))[:, 2].min()
                  for s in self._soles]
        return float(torch.stack(lowest).min())

    # -- commands ---------------------------------------------------------------------------------

    def _handle_command(self) -> None:
        got = self.seg.poll_command(self._command_seq)
        if got is None:
            return
        seq, command, args = got
        self._command_seq = seq
        if args is None or not isinstance(args, dict):
            self.seg.ack(seq, abi.ACK_REJECTED, "arguments are not a JSON object")
            return
        handler = {abi.CMD_RESET: self._reset, abi.CMD_PAUSE: self._pause, abi.CMD_RESUME: self._resume,
                   abi.CMD_SET_SUPPORT: self._set_support, abi.CMD_APPLY_DISTURBANCE: self._disturb,
                   abi.CMD_INJECT_FAULT: self._inject, abi.CMD_PRESCRIBE_POSE: self._prescribe,
                   abi.CMD_DETACH: self._detach, abi.CMD_SET_FIDELITY: self._set_fidelity,
                   abi.CMD_MOVE_GANTRY: self._move_gantry}.get(command)
        if handler is None:
            self.seg.ack(seq, abi.ACK_UNKNOWN, f"unknown command {command}")
            return
        try:
            message = handler(args) or ""
        except (KeyError, TypeError, ValueError) as e:
            self.seg.ack(seq, abi.ACK_REJECTED, f"{type(e).__name__}: {e}")
            return
        except Exception as e:  # noqa: BLE001 - a bad command must not take the host down
            self.seg.ack(seq, abi.ACK_FAILED, f"{type(e).__name__}: {e}")
            return
        self.seg.ack(seq, abi.ACK_OK, message)
        self._truth_due = True

    def _joint_vector(self, joint_pos: dict) -> torch.Tensor:
        q, _ = self.sim.joint_state()
        q = q.clone()
        for name, value in joint_pos.items():
            if name not in self.joints:
                raise ValueError(f"unknown joint {name!r}")
            lo, hi = self.desc.calibration_travel(name)
            if not (math.isfinite(float(value)) and lo <= float(value) <= hi):
                raise ValueError(f"{name}: {value} outside its travel [{lo:.3f}, {hi:.3f}]")
            q[0, self.joints.index(name)] = float(value)
        return q

    def _base_pose(self, pose) -> torch.Tensor:
        if self.support == "suspended":
            raise ValueError("a suspended session hangs at its gantry; reset it to a named pose")
        p = torch.tensor([pose], dtype=torch.float32, device=self.device)
        if p.shape != (1, 7) or not torch.isfinite(p).all() or abs(float(p[0, 3:].norm()) - 1) > 1e-4:
            raise ValueError("base_pose is [x, y, z, qx, qy, qz, qw] with a unit quaternion")
        return p

    def _named_pose(self, name: str, lift_m: float | None = None, *, xy: tuple[float, float] | None = None,
                    yaw: float | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The pose upright at the spawn, turned to the spawn's yaw (or at ``xy`` turned ``yaw``), its soles
        ``lift_m`` above the ground (the session's lift by default). On a terrain the base is as high as the ground
        under the robot's shapes asks."""
        from humanoid_sim.model.poses import STANDING_CLEARANCE_M

        q_desc, height = self._poses[name]
        names = list(self.desc.joints)
        q = torch.tensor([[float(q_desc[names.index(n)]) for n in self.joints]], device=self.device)
        x, y = self._spawn if xy is None else xy
        if yaw is None:
            yaw = self._spawn_yaw if xy is None else 0.0
        if self.ground is not None:
            height = rest_base_height(self.ground, *self._pose_shapes[name], (x, y), yaw)
        z = height + STANDING_CLEARANCE_M + (self._lift_m() if lift_m is None else lift_m)
        pose = [x, y, z, 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]
        return q, torch.tensor([pose], device=self.device)

    def _terrain_pose_shapes(self, usd: Path, robot: str) -> dict:
        """Each named pose's collision shapes in the upright base frame (points and radii), to rest it on the
        terrain."""
        from humanoid_sim.model.kinematics import collision_points_in_base

        return {name: collision_points_in_base(usd, self.sim.desc, q) for name, (q, _) in self._poses.items()}

    def _lift_m(self) -> float:
        return SUSPENDED_LIFT_M if self.support == "suspended" else 0.0

    def _harness_cable(self, *, dry_run: bool, level: bool = False) -> None:
        """The gantry cable at the harness hook, its unstretched length short of the overhead distance by the
        stretch that carries the robot's weight, so it holds the robot where it hangs: critically damped along the
        cable, and across it at ``support.swing_damping_ratio`` of the robot's swing as a pendulum from the anchor.
        The shoulders hang from a spreader bar ``support.spreader_width_m`` wide, or as wide as they are apart.
        With ``level`` the robot is first turned about the hook to the attitude it comes to rest in. With a crane
        (``--gantry``) whose travel reaches over the hook, the cable hangs from the crane's hook, the trolley placed
        over it and the hoist that stretch short; a suspended robot out of its reach is refused."""
        cfg = self._support_cfg
        if self._harness is None:
            raise ValueError(f"{self.desc.robot}: its description has no gantry attachment links and its profile "
                             "names no support.harness to suspend it by")
        mass = float(self._mass.sum())
        stiffness = mass * GRAVITY_M_S2 / cfg["full_weight_stretch_m"]
        env = torch.tensor([0], device=self.device)
        swing_damping, overhead_m, crane = 0.0, cfg["overhead_m"], None
        if not dry_run:
            hook, com = self._hook_and_com()
            if self.trolley is not None:
                crane = self.rig.over(hook, cfg["full_weight_stretch_m"])
                if crane is None and self.support == "suspended":
                    raise ValueError(f"the harness hook at {[round(float(v), 2) for v in hook]} is outside the "
                                     "gantry crane's travel: spawn the robot under it")
                if crane is not None:
                    overhead_m = self.rig.anchor_z_m - float(hook[2])
            reach_m = overhead_m + float((com - hook).norm())
            # The hook moves overhead / reach as fast as the centre of mass swings, so the damper there needs
            # (reach / overhead)^2 more to give the swing its ratio.
            swing_damping = (2.0 * cfg["swing_damping_ratio"] * mass * math.sqrt(GRAVITY_M_S2 / reach_m)
                             * (reach_m / overhead_m) ** 2)
            if level:
                self._level_under(hook, com)
        damping = 2.0 * math.sqrt(stiffness * mass)
        if crane is not None:
            self.trolley.place(env, torch.tensor(crane))
            self.sim.gantry.hang_hoist(env, **self._harness.attachment(), stiffness_n_m=stiffness,
                                       damping_n_s_m=damping, swing_damping_n_s_m=swing_damping,
                                       spreader_width_m=cfg["spreader_width_m"])
            return
        self.sim.gantry.hang_cable(
            env, self.sim.t_ns, **self._harness.attachment(),
            overhead_m=cfg["overhead_m"], length_breakpoints_s_m=[(0.0, cfg["overhead_m"] - cfg["full_weight_stretch_m"])],
            stiffness_n_m=stiffness, damping_n_s_m=damping, swing_damping_n_s_m=swing_damping,
            spreader_width_m=cfg["spreader_width_m"], dry_run=dry_run)

    def _hook_and_com(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The harness hook (midway between the shoulder links, whose origins are their joints, or between the
        attachment links) and the centre of mass, world frame."""
        data = self.robot.data
        hook = self.sim.gantry.harness_hook_w()
        com = (self._mass[:, None] * data.body_com_pos_w.torch[0]).sum(0) / self._mass.sum()
        return hook, com

    def _level_under(self, hook: torch.Tensor, com: torch.Tensor) -> None:
        """Turns the robot about the hook until its centre of mass hangs straight below it, the attitude it comes to
        rest in, so a hang starts without a swing. The hook, and so the cable's anchor above it, stays put; a pose
        held until the client attaches is held turned."""
        base = level_under(hook, com, self.robot.data.root_link_pose_w.torch[0]).unsqueeze(0)
        self.robot.write_root_pose_to_sim_index(root_pose=base)
        self.robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=self.device))
        self._poses_stale = True
        if self._prescribed is not None and self._prescribed[1] is not None:
            self._prescribed = (self._prescribed[0], base)

    def _hang(self, hang: Callable[..., None], *, harness: bool) -> None:
        """Hang a rope (``hang(dry_run=...)``): checked now, hung now while the body poses are current, else right
        after the next step (a pose written since the last step moved the robot without updating them)."""
        hang(dry_run=True)
        self._harness_hung = harness
        if self._poses_stale:
            self._rope_due = lambda: hang(dry_run=False)
        else:
            self._rope_due = None
            hang(dry_run=False)

    def _hang_harness(self, *, level: bool) -> None:
        """The harness cable; ``level`` turns the robot to rest under the hook first, for a hang that places the
        robot anyway (a session's start, a reset that moved the base), not one that hangs it where it is."""
        self._hang(lambda *, dry_run: self._harness_cable(dry_run=dry_run, level=level), harness=True)

    def _release_rope(self) -> None:
        self.sim.gantry.release(torch.tensor([0], device=self.device))
        self._rope_due = None
        self._harness_hung = False

    def _reset(self, args: dict, *, power_on: bool = False) -> str:
        """RESET: the robot back to a pose, the drive bank and the sensors' buffers emptied. The IMU keeps its bias
        (its turn-on bias and drift) unless ``power_on``, a new session."""
        if "joint_pos" in args:
            q, base = self._joint_vector(args["joint_pos"]), None
            if args.get("base_pose") is not None:
                base = self._base_pose(args["base_pose"])
        elif args.get("pose", "home") in self._poses:
            q, base = self._named_pose(args.get("pose", "home"))
        elif args["pose"] == "current":
            q, base = self.sim.joint_state()[0], None
        else:
            raise ValueError(f"unknown pose {args['pose']!r}")
        roped = self._rope_due is not None or bool(self.sim.gantry.mode[0] != NONE)
        harness = self._harness_hung or (self.support == "suspended" and (base is not None or not roped))
        self._write_pose(q, base)
        self.sim.reset_objects()
        env = torch.tensor([0], device=self.device)
        # A rope's anchor stays where it was hung: the harness is rehung where the robot now is (a suspended
        # session's robot goes back on it when the reset moves the base); a client's rope is released when the
        # reset moved the base away from it.
        if harness:
            self._release_rope()
            self._hang_harness(level=base is not None)
        elif roped and base is not None:
            self._release_rope()
        self.sim.plant.reset(env)
        self._drive_off = None
        self._measured.reset()
        for imu in self._imus():
            imu.reset(env, self.sim.t_ns, keep_seq=True, redraw_bias=power_on)
        self._prescribed = None
        self._disturbances.clear()
        self._joint_torques.clear()  # the plant's reset zeroed the external torque
        self._demand_seq = 0  # the client's next demands take effect again
        return "reset"

    def _write_pose(self, q: torch.Tensor, base: torch.Tensor | None) -> None:
        self._poses_stale = True
        if base is not None:
            self.robot.write_root_pose_to_sim_index(root_pose=base)
            self.robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=self.device))
        self.sim.write_joint_state(q, torch.zeros_like(q))

    def _set_fidelity(self, args: dict) -> str:
        imu = args["imu"]
        if imu not in ("ideal", "real"):
            raise ValueError(f"imu fidelity {imu!r}: ideal or real")
        for delivery in self._imus():
            delivery.set_noise(imu == "real")
        return f"imu {imu}"

    def _detach(self, args: dict) -> str:
        self.detached = True
        return "detached"

    def _pause(self, args: dict) -> str:
        self.paused = True
        return "paused"

    def _resume(self, args: dict) -> str:
        self.paused = False
        return "resumed"

    def _place(self, q: torch.Tensor, base: torch.Tensor) -> None:
        """Writes the pose at rest; a held prescribed pose is held there instead."""
        self._write_pose(q, base)
        if self._prescribed is not None:
            self._prescribed = (q, base)

    def _set_support(self, args: dict) -> str:
        kind = args["support"]
        env = torch.tensor([0], device=self.device)
        if kind == "free":
            in_place = args.get("in_place", False)
            if not isinstance(in_place, bool):
                raise ValueError("in_place: true or false")
            # A robot let down from a rope stands in the start pose where it hung, upright, keeping its heading;
            # one released in place is left as it is, as unhooking the rope leaves it.
            if self._rope_due is not None or bool(self.sim.gantry.mode[0] != NONE):
                self._release_rope()
                if in_place:
                    return "free"
                x, y, z, w = self.robot.data.root_link_pose_w.torch[0, 3:7].tolist()
                yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
                here = self.robot.data.root_link_pose_w.torch[0, :2].tolist()
                q, base = self._named_pose(self.start_pose, lift_m=0.0, xy=(here[0], here[1]), yaw=yaw)
                self._place(q, base)
            return "free"
        if kind == "suspended":
            # Back on the harness as a suspended session starts: the start pose at the spawn, under the hook.
            self._release_rope()
            self._place(*self._named_pose(self.start_pose, lift_m=SUSPENDED_LIFT_M))
            self._hang_harness(level=True)
            return "suspended"
        if kind != "gantry":
            raise ValueError(f"unknown support {kind!r}")
        t_ns, gantry = self.sim.t_ns, self.sim.gantry
        if "hoist" in args:
            h = args["hoist"]
            if self.trolley is None:
                raise ValueError("no gantry crane: start the host with one (--gantry)")
            stiffness, damping = float(h["stiffness_n_m"]), float(h["damping_n_s_m"])
            swing = float(h.get("swing_damping_n_s_m", 0.0))
            point, bodies = args.get("attachment_local_m"), args.get("attachment_bodies")

            def hang(*, dry_run):
                gantry.hang_hoist(env, attachment_b=None if bodies else point, attachment_bodies=bodies,
                                  stiffness_n_m=stiffness, damping_n_s_m=damping, swing_damping_n_s_m=swing,
                                  dry_run=dry_run)
        elif "cable" in args:
            c = args["cable"]
            bodies = args.get("attachment_bodies")
            attachment = None if bodies else args["attachment_local_m"]
            overhead, lengths = float(c["overhead_distance_m"]), c["length_breakpoints_s_m"]
            stiffness, damping = float(c["stiffness_n_m"]), float(c["damping_n_s_m"])

            def hang(*, dry_run):
                gantry.hang_cable(env, t_ns, attachment_b=attachment, attachment_bodies=bodies, overhead_m=overhead,
                                  length_breakpoints_s_m=lengths, stiffness_n_m=stiffness, damping_n_s_m=damping,
                                  dry_run=dry_run)
        else:
            tensions = args["tension_breakpoints_s_n"]
            points, bodies = args.get("attachment_local_m"), args.get("attachment_bodies")

            def hang(*, dry_run):
                gantry.hang_tension(env, t_ns, tensions, attachment_b=points, attachment_bodies=bodies,
                                    dry_run=dry_run)
        self._hang(hang, harness=False)
        return "gantry"

    def _move_gantry(self, args: dict) -> str:
        if self.trolley is None:
            raise ValueError("no gantry crane: start the host with one (--gantry)")
        xyz = [float(v) for v in args["position_m"]]
        frame = args.get("frame", "gantry")
        if len(xyz) != 3 or not all(map(math.isfinite, xyz)):
            raise ValueError("position_m: three finite numbers")
        if frame == "world":
            xyz = list(self.rig.from_world(xyz))
        elif frame != "gantry":
            raise ValueError(f"frame {frame!r}: gantry or world")
        if not self.rig.contains(xyz):
            raise ValueError(f"{[round(v, 3) for v in xyz]} is outside the gantry's travel: x {self.rig.travel_x_m}, "
                             f"y {self.rig.travel_y_m}, hook z {self.rig.hook_z_m}")
        self.trolley.set_command(torch.tensor([0], device=self.device), torch.tensor(xyz))
        return "moving to " + ", ".join(f"{v:.3f}" for v in xyz)

    def _disturb(self, args: dict) -> str:
        if "joint" in args or "drive" in args:
            return self._disturb_joint(args)
        body = self.robot.body_names.index(args["body"])
        force = torch.tensor(args.get("force_n", [0.0, 0.0, 0.0]), dtype=torch.float32, device=self.device)
        torque = torch.tensor(args.get("torque_nm", [0.0, 0.0, 0.0]), dtype=torch.float32, device=self.device)
        duration = float(args["duration_s"])
        if force.shape != (3,) or torque.shape != (3,) or not (0 < duration < math.inf) or not (
                torch.isfinite(force).all() and torch.isfinite(torque).all()):
            raise ValueError("force_n and torque_nm are finite 3-vectors, duration_s positive and finite")
        end = self.sim.t_ns + int(round(duration * NS_PER_S))
        self._disturbances.append(_Disturbance(body, force.view(1, 1, 3), torque.view(1, 1, 3), end))
        return f"until {end} ns"

    def _disturb_joint(self, args: dict) -> str:
        """A torque on one joint (``joint``, or the joint of a 1:1 ``drive``), constant or a sine at
        ``frequency_hz``, outside the drive's feedback; ``torque_nm`` 0 clears it."""
        if "drive" in args:
            drive = self.desc.drives.get(args["drive"])
            if drive is None or drive.crank is not None or len(drive.joints) != 1:
                raise ValueError(f"drive {args['drive']!r}: a 1:1 drive of this robot")
            name = drive.joints[0]
        else:
            name = args["joint"]
        if name not in self.joints:
            raise ValueError(f"unknown joint {name!r}")
        torque, frequency = float(args["torque_nm"]), float(args.get("frequency_hz", 0.0))
        duration = args.get("duration_s")
        if not (math.isfinite(torque) and math.isfinite(frequency) and frequency >= 0) or (
                duration is not None and not 0 < float(duration) < math.inf):
            raise ValueError("torque_nm finite, frequency_hz non-negative, duration_s positive or null")
        j = self.joints.index(name)
        if torque == 0.0:
            self._joint_torques.pop(j, None)
            return "cleared"
        end = None if duration is None else self.sim.t_ns + int(round(float(duration) * NS_PER_S))
        self._joint_torques[j] = (torque, frequency, end)
        return f"{name} until {end} ns" if end is not None else f"{name} until cleared"

    def _inject(self, args: dict) -> str:
        fault = args["fault"]
        if fault not in abi.FAULTS:
            raise ValueError(f"unknown fault {fault!r}; known: {list(abi.FAULTS)}")
        value = float(args.get("value", 1.0))
        drive = args.get("drive")
        d = None
        if fault == "encoder_freeze":
            if drive not in self.drives:
                raise ValueError(f"encoder_freeze needs a drive; known: {self.drives}")
            d = self.drives.index(drive)
        duration = args.get("duration_s")
        if duration is not None and not 0 < float(duration) < math.inf:
            raise ValueError("duration_s is positive and finite, or null (until cleared)")
        end = None if duration is None else self.sim.t_ns + int(round(float(duration) * NS_PER_S))
        if not math.isfinite(value):
            raise ValueError(f"{fault} value must be finite")
        if fault == "power_sag" and not 0.0 <= value <= 1.0:
            raise ValueError("power_sag value is the torque scale, in [0, 1]")
        key = (fault, d)
        self._clear_fault(key)
        if value == (1.0 if fault == "power_sag" else 0.0):  # the value that means no fault
            return "cleared"
        if fault == "encoder_freeze":
            held = (float(self._reading[0, d]), float(self._reading[1, d]))  # it sticks at the last reading it gave
            self._faults[key] = (end, held)
        elif fault == "imu_bias":
            self.sim.imu.gyro_bias += value
            self._faults[key] = (end, value)
        elif fault == "imu_spike":
            self.sim.imu.accel_bias += value
            self._faults[key] = (end if end is not None else self.sim.t_ns + self.period_ns, value)
        elif fault == "power_sag":
            self.sim.plant.bank.torque_scale.fill_(value)
            self._faults[key] = (end, value)
        return f"{fault} active"

    def _clear_fault(self, key) -> None:
        got = self._faults.pop(key, None)
        if got is None:
            return
        fault, value = key[0], got[1]
        if fault == "imu_bias":
            self.sim.imu.gyro_bias -= value
        elif fault == "imu_spike":
            self.sim.imu.accel_bias -= value
        elif fault == "power_sag":
            self.sim.plant.bank.torque_scale.fill_(1.0)

    def _prescribe(self, args: dict) -> str:
        if args.get("release"):
            self._prescribed = None
            return "released"
        q = self._joint_vector(args.get("joint_pos", {}))
        base = self._base_pose(args["base_pose"]) if args.get("base_pose") is not None else None
        clearance = args.get("floor_clearance_m")
        if clearance is not None:
            if base is None or not (math.isfinite(float(clearance)) and float(clearance) >= 0):
                raise ValueError("floor_clearance_m needs a base_pose and a finite non-negative height")
            self._write_pose(q, base)
            base = base.clone()
            base[0, 2] += float(clearance) - self._lowest_sole_z()
        self._prescribed = (q, base)
        self._write_pose(q, base)
        return "prescribed"

    # -- demands ----------------------------------------------------------------------------------

    def _take_demands(self) -> None:
        """Every ring record not taken yet, oldest first, each sent at its plant time (the client's send time through
        the clock mapping: the step's deadline when paced, else the last feedback's)."""
        try:
            got = self.seg.regions["demands"].read()
        except abi.StaleRead:  # the client is mid-write: take it next step
            return
        if got is None or got[0] == self._demand_seq:
            return
        seq, rec = got
        if int(rec["session_id"]) != self.session_id:
            return  # a client of an earlier session
        self._demand_seq = seq
        count = int(rec["count"])
        if count <= self._demands_taken:
            return
        if not self.attached:
            self.attached = True
            self._prescribed = None  # the start pose is released when the client arrives
        self._client_mono_ns = int(rec["written_mono_ns"])
        first = max(self._demands_taken, count - abi.DEMAND_RING)
        self._demand_overruns += first - self._demands_taken
        n = len(self.drives)
        records = [rec["ring"][k % abi.DEMAND_RING] for k in range(first, count)]
        sent_ns = torch.tensor([int(r["sent_mono_ns"]) - self._mono_minus_plant_ns for r in records])
        arrivals = command_arrival_ns(sent_ns, self._no_latency.expand(len(records), -1), self._arrival_delays,
                                      self._jitter_ns, self._jitter_generator).numpy()  # one draw per record and drive
        for record, arrival in zip(records, arrivals, strict=True):
            self._intake(record["drive"][:n], arrival)
        self._demands_taken = count
        running = rec["ring"][(count - 1) % abi.DEMAND_RING]["drive"][:n]["law"] != abi.LAW_DISABLED
        self._set_drives_off(~running)

    def _set_drives_off(self, off: np.ndarray) -> None:
        """Back-drive friction on the joints of the 1:1 drives that are off (:meth:`PlantCore.joint_friction`). The
        demands reach the plant through a CUDA graph, which cannot flag the change itself: this does, on a change
        of the on/off pattern."""
        if self._drive_off is not None and np.array_equal(off, self._drive_off):
            return
        self._drive_off = off.copy()
        plant = self.sim.plant
        plant.drive_off.copy_(torch.from_numpy(off).to(plant.drive_off.device)[plant.backdrive_drives].unsqueeze(0))
        plant.friction_changed = True

    def _client_lost(self) -> bool:
        return self.attached and abi.mono_ns() - self._client_mono_ns > self.client_timeout_ns

    # -- stepping and publishing ------------------------------------------------------------------

    def _before_physics(self) -> None:
        if self._prescribed is not None:
            self._write_pose(*self._prescribed)
        t = self.sim.t_ns
        self._disturbances = [x for x in self._disturbances if x.end_ns > t]
        composer = self.robot.instantaneous_wrench_composer
        for x in self._disturbances:
            composer.add_forces_and_torques_index(forces=x.force, torques=x.torque, body_ids=[x.body_id],
                                                  env_ids=torch.tensor([0], device=self.device), is_global=True)
        self._apply_joint_torques(t)
        for key, (end, _) in list(self._faults.items()):
            if end is not None and t >= end:
                self._clear_fault(key)

    def _apply_joint_torques(self, t: int) -> None:
        """The joint disturbances' torques for the step starting at ``t``, into the plant (a copy only while any
        is active, and one to clear the last)."""
        expired = [j for j, (_, _, end) in self._joint_torques.items() if end is not None and t >= end]
        for j in expired:
            del self._joint_torques[j]
        if not self._joint_torques and not self._joint_torque_active:
            return
        value = np.zeros(len(self.joints))
        for j, (torque, frequency, _) in self._joint_torques.items():
            value[j] = torque * math.sin(2 * math.pi * frequency * t / NS_PER_S) if frequency else torque
        physical = self.sim.plant.solver_map.joint_names
        cols = [physical.index(n) for n in self.joints]
        self.sim.plant.external_torque[0, cols] = torch.as_tensor(value, device=self.device,
                                                                dtype=self.sim.plant.cfg.dtype)
        self._joint_torque_active = bool(self._joint_torques)

    def step(self) -> None:
        """One period: command, demands, physics, publish (no pacing)."""
        if self._deadline_ns is not None:  # paced: the plant time this step starts at is its deadline
            self._mono_minus_plant_ns = self._deadline_ns - self.sim.t_ns
        self._handle_command()
        self._take_demands()
        if not self.paused:
            self._before_physics()
            self.sim.step()
            self.step_count += 1
            self._poses_stale = False
            if self._rope_due is not None:
                hang, self._rope_due = self._rope_due, None
                hang()
        self._publish()

    def _publish(self) -> None:
        """Feedback every step; truth every ``truth_every`` steps (its ``sim_time_ns`` says when). Both come to the
        host in transfers queued behind the step, waited for once."""
        truth_due = self.step_count % self.truth_every == 0 or self._truth_due
        feedback = self._to_host("feedback", self._feedback_flat(), wait=False)
        truth = self._to_host("truth", self._truth_flat(), wait=False) if truth_due else None
        self._wait_copies()
        self._write_feedback(feedback)
        if truth_due:
            self._write_truth(truth)
            self._truth_due = False
        self.seg.heartbeat()

    def _publish_feedback(self) -> None:
        self._write_feedback(self._to_host("feedback", self._feedback_flat()))

    def _publish_truth(self) -> None:
        self._write_truth(self._to_host("truth", self._truth_flat()))

    def _to_host(self, name: str, value: torch.Tensor, *, wait: bool = True) -> np.ndarray:
        """``value`` on the host, as NumPy (a pinned buffer per ``name``, reused: copy out before the next call). With
        ``wait=False`` the copy is only queued: call :meth:`_wait_copies` before reading it."""
        if self._copied is None:
            return value.numpy()
        buf = self._pinned.get(name)
        if buf is None or buf.shape != value.shape or buf.dtype != value.dtype:
            buf = self._pinned[name] = torch.empty(value.shape, dtype=value.dtype, pin_memory=True)
        buf.copy_(value, non_blocking=True)
        if wait:
            self._wait_copies()
        return buf.numpy()

    def _wait_copies(self) -> None:
        if self._copied is not None:
            self._copied.record()
            self._copied.synchronize()

    def _feedback_flat(self) -> torch.Tensor:
        """The feedback's fields as one float64 vector on the device; the integer fields travel bit-for-bit."""
        return self._packet(self.sim.t_ns)

    def _write_feedback(self, host: np.ndarray) -> None:
        sim, n = self.sim, len(self.drives)
        h = sim.imu.samples.gyro.shape[1]
        drive = host[: 4 * n].reshape(4, n)
        self._reading = drive[:2].copy()  # what the master read (position, velocity), before a frozen encoder
        for (position, velocity), d in self._frozen_encoders():
            drive[0, d], drive[1, d] = position, velocity
        gyro = host[4 * n: 4 * n + 3 * h].reshape(h, 3)
        accel = host[4 * n + 3 * h: 4 * n + 6 * h].reshape(h, 3)
        ints = host[4 * n + 6 * h: 4 * n + 9 * h + 1].view(np.int64)
        seqs, sample_ns, stamp_ns, total = ints[:h], ints[h:2 * h], ints[2 * h:3 * h], int(ints[3 * h])

        now = abi.mono_ns()
        # The record's plant time on the host's clock is the schedule's: the deadline of the step's end, not the
        # moment this code ran, so the host's compute jitter does not reach a client's mapping of its IMU stamps (or
        # this host's of the client's demands). Without pacing (step() called directly) it is the moment of writing.
        at_ns = now if self._deadline_ns is None else self._deadline_ns + self.period_ns
        rec = np.zeros((), abi.FEEDBACK)
        rec["step"], rec["sim_time_ns"], rec["written_mono_ns"] = self.step_count, sim.t_ns, at_ns
        rec["late_steps"], rec["paused"], rec["num_drives"] = self.late_steps, self.paused, n
        rec["keeping_up"] = self._keeping_up(now)
        rec["imu_total"] = total
        rec["demand_records"], rec["demand_overruns"] = self._demands_taken, self._demand_overruns
        self._mono_minus_plant_ns = at_ns - sim.t_ns
        valid = min(total, h, abi.IMU_SAMPLES)
        rec["imu_count"] = valid
        for k, name in enumerate(abi.DRIVE_FEEDBACK.names):
            rec["drive"][name][:n] = drive[k]
        imu_rec = rec["imu"]
        imu_rec["seq"][:valid], imu_rec["sample_ns"][:valid], imu_rec["stamp_ns"][:valid] = \
            seqs[:valid], sample_ns[:valid], stamp_ns[:valid]
        imu_rec["gyro_rad_s"][:valid], imu_rec["specific_force_m_s2"][:valid] = gyro[:valid], accel[:valid]
        if self.imu_log is not None:
            self.imu_log.append(imu_rec[:valid])
        at = 4 * n + 9 * h + 1  # the extra IMUs follow the body IMU's integers: gyro, specific force, integers each
        for name, log in self.extra_imu_logs.items():
            gyro_x, accel_x = host[at: at + 3 * h].reshape(h, 3), host[at + 3 * h: at + 6 * h].reshape(h, 3)
            log.append(imu_samples(gyro_x, accel_x, host[at + 6 * h: at + 9 * h + 1].view(np.int64), h))
            at += 9 * h + 1
        self.seg.regions["feedback"].write(rec)

    def _truth_flat(self) -> torch.Tensor:
        """The truth's fields as one float64 vector on the device, both soles batched (21 values each)."""
        sim = self.sim
        q, qd = sim.joint_state()
        data = self.robot.data
        mass = self._mass.sum()
        com = (self._mass @ data.body_com_pos_w.torch[0]) / mass
        pose = data.body_link_pose_w.torch[0, self._sole_ids]  # [soles, 7]
        points = _quat_rotate(pose[:, None, 3:].expand(-1, self._sole_points.shape[1], 4), self._sole_points)
        lowest = (pose[:, None, 2] + points[:, :8, 2]).amin(dim=1)
        face = pose[:, None, :2] + points[:, 8:12, :2]
        axes = points[:, 12:15]  # the plate's axes in the world
        span = 2 * (axes[:, 0, 2].abs() * self._sole_half[:, 0] + axes[:, 1, 2].abs() * self._sole_half[:, 1])
        normal = self.sim.backend.contacts.data.net_forces_w.torch[0, self._sole_contacts, 2]
        soles = torch.cat([pose, lowest[:, None], normal[:, None], axes[:, 2], span[:, None], face.reshape(-1, 8)], 1)
        crane = (torch.full((6,), float("nan"), device=self.device) if self.trolley is None
                 else torch.cat([self.trolley.position[0], self.trolley.command[0]]))
        return torch.cat([data.root_link_pose_w.torch[0], data.root_link_vel_w.torch[0], com, q[0], qd[0],
                          sim.gantry.tension_n[:1], mass.view(1), soles.reshape(-1), sim.gantry.top_w[0],
                          sim.gantry.harness_w[0], crane, sim.gantry.strap_top_w[0].reshape(-1),
                          sim.gantry.strap_bottom_w[0].reshape(-1)]).to(torch.float64)

    def _write_truth(self, flat: np.ndarray) -> None:
        sim, nj = self.sim, len(self.joints)
        i = 0

        def take(k):
            nonlocal i
            out = flat[i:i + k]
            i += k
            return out

        root_np, vel_np, com_np, q_np, qd_np = take(7), take(6), take(3), take(nj), take(nj)
        tension, mass = take(1)[0], take(1)[0]
        t = np.zeros((), abi.TRUTH)
        t["sim_time_ns"] = sim.t_ns
        t["base_position_m"], t["base_quat_xyzw"] = root_np[:3], root_np[3:]
        t["base_lin_vel_m_s"], t["base_ang_vel_rad_s"], t["com_m"] = vel_np[:3], vel_np[3:], com_np
        t["gantry_tension_n"], t["mass_kg"], t["num_joints"] = tension, mass, nj
        t["joint_pos_rad"][:nj], t["joint_vel_rad_s"][:nj] = q_np, qd_np
        for k in range(len(self._soles)):
            s = take(21)
            t["sole"]["position_m"][k], t["sole"]["quat_xyzw"][k] = s[:3], s[3:7]
            t["sole"]["lowest_z_m"][k], t["sole"]["normal_force_n"][k] = s[7], s[8]
            t["sole"]["plate_normal_w"][k], t["sole"]["plate_face_height_span_m"][k] = s[9:12], s[12]
            t["sole"]["face_xy_m"][k] = s[13:21].reshape(4, 2)
        t["gantry_top_m"], t["gantry_harness_m"] = take(3), take(3)
        t["gantry_position_m"], t["gantry_command_m"] = take(3), take(3)
        p = sim.gantry.strap_top_w.shape[1]
        t["gantry_strap_top_m"], t["gantry_strap_bottom_m"] = float("nan"), float("nan")
        t["gantry_strap_top_m"][:p] = take(3 * p).reshape(p, 3)
        t["gantry_strap_bottom_m"][:p] = take(3 * p).reshape(p, 3)
        self.seg.regions["truth"].write(t)
        if self.trajectory is not None:
            self.trajectory.append(t, self.session_id)

    def _frozen_encoders(self):
        for (fault, d), (_, held) in self._faults.items():
            if fault == "encoder_freeze":
                yield held, d

    def _keeping_up(self, now: int) -> bool:
        return now - self._last_late_ns > KEEPING_UP_WINDOW_NS

    # -- real-time loop ---------------------------------------------------------------------------

    def stop(self, *_) -> None:
        self._stop = True

    def run(self, max_steps: int | None = None) -> int:
        """Serve in real time until ``max_steps`` periods, a stop request, or the client detaches or is lost."""
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, self.stop)
            except ValueError:
                pass  # not the main thread
        code = EXIT_DONE
        deadline = abi.mono_ns()
        periods = 0
        try:
            while not self._stop and (max_steps is None or periods < max_steps):
                now = abi.mono_ns()
                if now < deadline:
                    if deadline - now > SPIN_NS:
                        time.sleep((deadline - now - SPIN_NS) / NS_PER_S)
                    while abi.mono_ns() < deadline:
                        pass
                elif now - deadline > self.period_ns:
                    self.late_steps += 1
                    self._last_late_ns = now
                    deadline = now
                self._deadline_ns = deadline
                began = abi.mono_ns()
                self.step()
                cost = abi.mono_ns() - began
                self._paced_steps += 1
                self._cost_ns_total += cost
                self._cost_ns_max = max(self._cost_ns_max, cost)
                self.overrun_steps += cost > self.period_ns
                periods += 1
                if self.detached:
                    code = EXIT_DETACHED
                    break
                if self._client_lost():
                    code = EXIT_CLIENT_LOST
                    break
                deadline += self.period_ns
        finally:
            self._deadline_ns = None
            self.seg.end()
        return code

    def close(self) -> None:
        if self.trajectory is not None:  # first: what is recorded must reach the files whatever fails below
            self.trajectory.close()
            for log in (self.imu_log, *self.extra_imu_logs.values()):
                log.close()
        self.seg.end()
        self.seg.close()
        self.sim.close()

    def status(self) -> dict:
        """The session's counters. ``step_ms_mean`` and ``step_ms_max`` are the wall cost of the paced steps (the
        step's own work, not the wait for its deadline) and ``overrun_steps`` those that cost more than the period:
        a host whose mean step costs more than the period cannot keep up, however its late steps are counted."""
        paced = max(self._paced_steps, 1)
        return {"session_id": self.session_id, "steps": self.step_count, "late_steps": self.late_steps,
                "overrun_steps": self.overrun_steps, "step_ms_mean": round(self._cost_ns_total / paced / 1e6, 4),
                "step_ms_max": round(self._cost_ns_max / 1e6, 4), "sim_time_s": self.sim.t_ns / NS_PER_S,
                "attached": self.attached}
