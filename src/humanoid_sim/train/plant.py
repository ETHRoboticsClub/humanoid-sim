"""RobotPlant: the batched plant inside an Isaac Lab scene, for training.

The environment owns the scene (:func:`~humanoid_sim.train.scene.robot_scene_cfg`) and the stepping; the plant
sits between demands and the solver:

* :meth:`RobotPlant.submit` queues one SI ``DriveDemand`` per env and drive, sent at ``sent_ns``; it
  takes effect after the randomized ``latency`` before the drive (per env and drive) and then the drive's own
  delay (its model's ``drive_delay_ns``, :mod:`humanoid_sim.devices.models`);
* :meth:`RobotPlant.pre_physics`, once before every physics step (an action term's ``apply_actions``): samples
  the sensors at the step start, runs the drive bank over the step, writes the solver PD targets and applies
  :attr:`RobotPlant.gantry` (a :class:`~humanoid_sim.world.supports.Gantry`: no rope until a task hangs one, and
  resets keep it);
* with ``physics.link_feedback`` the drive closes on the link as the robot's does (P on the link angle, D on the drive
  side's velocity, the link's angle reported): see :mod:`humanoid_sim.transmissions.compliance`; a give or a crank spring
  may carry play (``physics.joint_give.play_rad``, ``physics.ankle_compliance.play_rad``), which the plant moves the
  spring's target for every physics step; an ankle's crank springs may carry play in the foot's pitch alone
  (``physics.ankle_compliance.pitch_play_rad``), with the foot's pitch and roll stiffness
  set apart (``pitch_stiffness_nm_per_rad``, ``roll_stiffness_nm_per_rad``), and the drive may close on the link for the give and not for the
  cranks (``physics.link_feedback``: a mapping), so the ankle's compliance sits behind what the drive reports;
* :meth:`RobotPlant.measured` is what the robot's host would read: drive feedback as the drive reports it (its
  position offset included, in whole encoder counts with ±1 count of jitter, velocity in whole motor-encoder
  increments per controller sample (EPOS4 0x34CA), torque with its noise;
  :class:`~humanoid_sim.devices.reporting.DriveReporting`) as the master holds it between the drive's samples
  (:class:`~humanoid_sim.devices.sampling.FeedbackSampler`), a short per-step history of it, and the raw IMU samples
  received so far (sensor frame, receipt stamps). :meth:`RobotPlant.truth` is everything else, for critics and
  rewards;
* :meth:`RobotPlant.reset` writes the state of the envs being reset and redraws their device parameters;
  :meth:`RobotPlant.set_level` redraws everything at a new randomization level (solver writes: rare);
* the solver PD runs at constant per-episode gains: the description's baseline (``TrainPlantCfg.solver_gains``
  ``"baseline"``, the default), or the gains of the demand each reset puts in force, realized scales included
  (``"demand"``: the solver integrates the drive's PD; :mod:`humanoid_sim.core`), which :meth:`RobotPlant.pre_physics`
  writes to the solver before the first step after the reset;
* :meth:`RobotPlant.log` writes named signals of a few envs into a Rerun recording at plant time
  (:class:`~humanoid_sim.signals.log.SignalLog`, attached with :meth:`RobotPlant.attach_log`): a host copy per
  call, so for inspection runs, not steady-state training.

Time is integer nanoseconds from construction, one physics period per :meth:`pre_physics`. Joint order is the
description's; drive order is the description's drive order. No host syncs in steady state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import torch

from humanoid_sim.core import PlantCfg, PlantCore
from humanoid_sim.devices.demand import DriveDemand
from humanoid_sim.devices.feedback import DriveFeedback
from humanoid_sim.devices.models import drive_models
from humanoid_sim.devices.winding import profile_current
from humanoid_sim.model.asset import load_profile
from humanoid_sim.model.description import Description
from humanoid_sim.physics.crank_stops import scaled_solref
from humanoid_sim.randomization import PARAMS, ParamSpec, Randomizer, parse_specs
from humanoid_sim.sensors import rigs
from humanoid_sim.sensors.imu import ImuDelivery, ImuSamples, mount_misalignment_rad, pending_slots
from humanoid_sim.timing.arrival import command_arrival_ns, command_jitter_ns
from humanoid_sim.timing.clock import NS_PER_S
from humanoid_sim.transmissions.compliance import load_tilt
from humanoid_sim.world.harness import resolve_harness
from humanoid_sim.world.supports import Gantry


@dataclass
class TrainPlantCfg:
    robot: str = "ethrc_v1"
    randomization: list[ParamSpec | dict] = field(default_factory=list)
    level: float = 1.0
    seed: int = 0
    feedback_history: int = 16  # physics steps of drive feedback kept for :meth:`RobotPlant.measured`
    reporting: bool = True  # measured drive feedback quantized as the drive reports it
    feedback_noise: bool = True  # with reporting: torque noise (profile devices.feedback_noise)
    feedback_sampling: bool = True  # hold the drive's last sample between samples (profile devices.feedback_sampling)
    cuda_graph: bool = False  # capture drive math and IMU delivery; CUDA only
    compile: bool = False  # fuse drive and IMU math before capture; requires cuda_graph
    queue_capacity: int = 8  # demands in flight per env: ≥ (max latency + drive delay) / demand period + 1
    physics_overrides: dict = field(default_factory=dict)  # explicit profile overrides, shared with scene construction
    # Kamino worlds over their contact capacity: stop the run (False), or leave them to the consumer, which reads
    # ``physics.contact_capacity.kamino_contact_overflow()`` after each physics step and ends those episodes (True).
    flag_contact_overflow: bool = False
    # The solver PD's per-episode gains (PlantCfg.solver_gains): "baseline", the description's, every drive's own gains
    # target-shaped on top (explicit over the step); "demand", each env's reset demand's (its realized scales included),
    # integrated by the solver (implicitly on Kamino; MJWarp's rk4 is explicit), written at reset.
    solver_gains: str = "baseline"
    # Move every shaped target ahead by one period of the joint's velocity (PlantCfg.target_lead): the implicit PD's
    # P term then lags no more than the drive's own loop does. Meant with solver_gains "demand" on Kamino.
    target_lead: bool = False


@dataclass
class Measured:
    drive: DriveFeedback  # [E, D] as reported: offset included, quantized (TrainPlantCfg.reporting)
    history: DriveFeedback  # [E, H, D], newest first, one per physics step
    history_ns: torch.Tensor  # [E, H] time of each history entry (-1: none yet)
    imu: ImuSamples | None


@dataclass
class Truth:
    joint_pos: torch.Tensor  # [E, J] URDF joint coordinates
    joint_vel: torch.Tensor
    root_pose_w: torch.Tensor  # [E, 7] position, quaternion xyzw (env frame origin not subtracted)
    root_lin_vel_w: torch.Tensor  # [E, 3]
    root_ang_vel_b: torch.Tensor  # [E, 3]
    # [E, D] physical drive frame, no offsets; with physics.link_feedback its position is the link's (the drive side's
    # plus the give or crank spring angle), as the drive regulates and reports it
    drive: DriveFeedback
    contact_forces_w: torch.Tensor | None  # [E, B, 3] net force per body
    # [E, C] each crank arm's angle past its drive's reading (drive frame), in RobotPlant.cranks order; None without
    # ankle compliance. The foot's own deflection is in joint_pos.
    ankle_spring_rad: torch.Tensor | None = None
    # [E, G] each give joint's link angle past the joint's reading (the drive's side, ``joint_pos``), in the joint's own
    # coordinates, in RobotPlant.give_joints order; None without joint give. The link's angle is the sum.
    joint_give_rad: torch.Tensor | None = None
    # [E, T] each load-tilt joint's angle: the link past what the joint's reading (``joint_pos``) implies, in the joint's
    # own coordinates, in RobotPlant.tilt_joints order; None without load tilt.
    load_tilt_rad: torch.Tensor | None = None


def command_latency_ns(profile: dict, drive_delay_ns: torch.Tensor) -> torch.Tensor:
    """Each drive's nominal latency before it ``[D]`` (int ns): the profile's measured ``devices.command_path``
    ``frame_to_drive_ns`` less the drive's own delay; zero without one (an ideal controller path)."""
    path = profile["devices"].get("command_path")
    if path is None:
        return torch.zeros_like(drive_delay_ns)
    total = path["frame_to_drive_ns"]
    if not isinstance(total, int) or isinstance(total, bool) or total < 0:
        raise ValueError(f"devices.command_path.frame_to_drive_ns {total!r}: expected a non-negative integer of ns")
    out = total - drive_delay_ns
    if (out < 0).any():
        raise ValueError(f"devices.command_path.frame_to_drive_ns {total} is shorter than a drive's own delay "
                         f"({int(drive_delay_ns.max())} ns)")
    return out


def imu_latency_ns(profile: dict) -> int:
    """The IMU's nominal latency (int ns): the profile's measured ``devices.imu_path`` ``sample_to_host_ns``; zero
    without one (samples reach the consumer as delivered)."""
    path = profile["devices"].get("imu_path")
    if path is None:
        return 0
    total = path["sample_to_host_ns"]
    if not isinstance(total, int) or isinstance(total, bool) or total < 0:
        raise ValueError(f"devices.imu_path.sample_to_host_ns {total!r}: expected a non-negative integer of ns")
    return total


def imu_latency_bounds(specs, nominal_ns: int) -> tuple[float, float]:
    """The least and greatest ``imu_latency`` (ns) the specs can draw around ``nominal_ns``, in their order."""
    lo = hi = float(nominal_ns)
    for s in specs:
        if s.param != "imu_latency":
            continue
        if s.dist == "normal":
            raise ValueError("imu_latency needs a bounded distribution (uniform, log_uniform or discrete_uniform)")
        a, b = (v * NS_PER_S for v in s.range) if s.op != "scale" else s.range
        if s.op == "scale":
            if a < 0:
                raise ValueError("imu_latency: a scale below 0")
            lo, hi = lo * a, hi * b
        elif s.op == "add":
            lo, hi = lo + a, hi + b
        else:
            lo, hi = a, b
    return lo, hi


def tilt_load_floor(specs, nominal: float) -> float:
    """The least ``load_tilt_saturation_load`` (N) the specs can draw around ``nominal``, specs in their order (each
    taken to apply to every joint, and a draw to leave the joint at its value or move it): the check that the saturation
    load stays positive without reading a draw back at every reset."""
    lo = float(nominal)
    for s in specs:
        if s.param != "load_tilt_saturation_load":
            continue
        if s.dist == "normal":
            raise ValueError("load_tilt_saturation_load needs a bounded distribution (uniform, log_uniform or "
                             "discrete_uniform)")
        a, b = s.range
        new = {"set": a, "scale": lo * min(a, 1.0), "add": lo + min(a, 0.0)}[s.op]
        lo = min(lo, new)
    return lo


class RobotPlant:
    _stops = None  # StopSolref when crank_stop_stiffness or crank_stop_damping is randomized on MJWarp
    _kamino_stops = None  # KaminoCrankStops: on Kamino, when the profile or the randomization asks for soft stops
    tilts = None  # {joint: tilt joint} of an asset with load tilt (set at construction)
    lash_ids = torch.empty(0, dtype=torch.long)  # the give joints' and crank springs' solver ids (``_init_lash``)
    link_feedback = False  # some drive closes on the link (``physics.link_feedback``)
    pitch_joints: list[str] = []  # the ankles' pitch hinges that carry pitch lash (``_init_lash``)

    def __init__(self, robot, cfg: TrainPlantCfg | None = None, *, imu=None, contacts=None, physics_manager=None):
        """``robot``: the scene's articulation; ``imu`` / ``contacts``: its sensors (optional);
        ``physics_manager``: ``env.sim.physics_manager`` (needed to randomize shape friction)."""
        self.cfg = cfg = cfg or TrainPlantCfg()
        if cfg.compile and not cfg.cuda_graph:
            raise ValueError("TrainPlantCfg.compile requires cuda_graph")
        self.robot, self.imu_sensor, self.contacts = robot, imu, contacts
        self.desc = Description.load(cfg.robot)
        self.profile = load_profile(cfg.robot, physics_overrides=cfg.physics_overrides)
        self.num_envs = e = robot.num_instances
        self.device = torch.device(robot.device)
        self.period_ns = int(self.profile["physics"]["period_ns"])
        self.joints = list(self.desc.joints)
        self.joint_ids = torch.tensor([robot.joint_names.index(n) for n in self.joints], device=self.device)
        self.native_state = None
        self._native_ids = None  # solver joint ids of the native DOFs, built on the first write
        physical = None
        if self.profile["model"].get("ankle_representation") == "native":
            from humanoid_sim.model.native_state import NativeState
            from humanoid_sim.transmissions.drive_map import native_joint_names

            physical = native_joint_names(self.desc)
            self.native_state = NativeState(self.desc, device=self.device,
                                            compile_batch_size=e if cfg.compile else None)
        self.core = PlantCore(self.desc, self.joints, e, PlantCfg(robot=cfg.robot, physics_period_ns=self.period_ns,
                                                                  queue_capacity=cfg.queue_capacity,
                                                                  **profile_current(self.profile),
                                                                  solver_gains=cfg.solver_gains,
                                                                  target_lead=cfg.target_lead,
                                                                  device=str(self.device)), solver_joint_names=physical)
        self.solver_joint_ids = torch.tensor([robot.joint_names.index(n) for n in self.core.solver_map.joint_names],
                                            device=self.device)
        # Ankle linkage compliance: the asset's crank springs (transmissions/compliance.py), by crank drive.
        from humanoid_sim.transmissions.compliance import spring_joints

        springs = spring_joints(self.desc) if self.native_state is not None else {}
        present = [n in robot.joint_names for n in springs.values()]
        if any(present) and not all(present):
            raise ValueError("the articulation has some of the ankle crank springs, not all")
        self.cranks = [d for d in self.desc.drives if self.desc.drives[d].crank is not None]
        self.springs = springs if all(present) and springs else {}
        self.spring_ids = torch.tensor([robot.joint_names.index(self.springs[d]) for d in self.cranks
                                        if d in self.springs], device=self.device, dtype=torch.long)
        self._spring_sign = torch.tensor([float(self.desc.drives[d].sign) for d in self.cranks if d in self.springs],
                                         device=self.device)
        # Joint give: the asset's springs behind drive joints (transmissions/compliance.py), by joint.
        from humanoid_sim.transmissions.compliance import give_joint

        self.give_joints = [n for n in self.joints if give_joint(n) in robot.joint_names]
        self.gives = {n: give_joint(n) for n in self.give_joints}
        self.give_ids = torch.tensor([robot.joint_names.index(g) for g in self.gives.values()], device=self.device,
                                     dtype=torch.long)
        # Load tilt: the asset's stiff joints behind leg joints, whose target the plant sets from the leg's sole load.
        from humanoid_sim.transmissions.compliance import tilt_joint

        self.tilt_joints = [n for n in self.joints if tilt_joint(n) in robot.joint_names]
        self.tilts = {n: tilt_joint(n) for n in self.tilt_joints}
        self.tilt_ids = torch.tensor([robot.joint_names.index(t) for t in self.tilts.values()], device=self.device,
                                     dtype=torch.long)
        self._tilt_soles = self._tilt_sole_contacts(contacts)
        # The drive of each tilt joint and its sign (a torque through the joint, joint frame = sign * drive frame), and the
        # stiffness the tilt joints hold their target with: the plant adds that torque over this to the target.
        self._tilt_drives = torch.tensor([list(self.core.map.drive_names).index(self.desc.joints[n].device)
                                          for n in self.tilt_joints], device=self.device, dtype=torch.long)
        self._tilt_sign = torch.tensor([float(self.desc.drives[self.desc.joints[n].device].sign)
                                        for n in self.tilt_joints], device=self.device)
        self._tilt_k = robot.data.joint_stiffness.torch[:, self.tilt_ids].clone()
        self.drives = self.core.map.drive_names
        d = len(self.drives)
        self._init_lash()
        self.t_ns = 0
        models = drive_models(self.desc)
        self.drive_models = [models[n] for n in self.drives]
        self.drive_delay_ns = torch.tensor([m.drive_delay_ns for m in self.drive_models], dtype=torch.int64,
                                           device=self.device)
        self.command_latency_ns = command_latency_ns(self.profile, self.drive_delay_ns)  # [D] nominal
        self.latency_ns = self.command_latency_ns.expand(e, -1).clone()  # before the drive, randomized
        self._targets = robot.data.default_joint_pos.torch.clone()
        self._physics_manager = physics_manager
        # No rope until hung; its attachment points are the description's gantry attachment links, else the profile's.
        self.gantry = Gantry(robot, harness=resolve_harness(self.desc, self.profile["support"]["harness"]))
        # Every env starts at the articulation's default joint state, the pose the scene chose (standing or flat
        # feet). (At spawn the joints sit at the URDF zero, the calibration pose.)
        robot.write_joint_state_to_sim_index(position=self._targets.clone(), velocity=torch.zeros_like(self._targets))

        h = cfg.feedback_history
        z = torch.zeros(e, h, d, device=self.device)
        self._hist = DriveFeedback(z.clone(), z.clone(), z.clone(), z.clone())
        self._hist_ns = torch.full((e, h), -1, dtype=torch.int64, device=self.device)

        self.reporting = None
        if cfg.reporting and self.profile.get("devices", {}).get("encoders"):  # else exact values
            from humanoid_sim.devices.reporting import DriveReporting

            self.reporting = DriveReporting.for_drives(self.desc, self.drives, self.profile, device=self.device,
                                                       seed=cfg.seed + 2, noise=cfg.feedback_noise)
        self.sampler = None
        if cfg.feedback_sampling:  # None without the profile's devices.feedback_sampling: every step reports
            from humanoid_sim.devices.sampling import FeedbackSampler

            self.sampler = FeedbackSampler.for_robot(self.desc, self.profile, e, d, device=self.device,
                                                     seed=cfg.seed + 3)
        self.command_jitter_ns = command_jitter_ns(self.profile)  # the profile's measured spread of a demand's arrival
        self._jitter_generator = torch.Generator(device=self.device).manual_seed(cfg.seed + 4)
        specs = parse_specs(cfg.randomization)
        self.imu_latency_ns = imu_latency_ns(self.profile)  # nominal
        self.imu_mount_rad = mount_misalignment_rad(self.profile)  # nominal rotation of the sensor in its mount
        self.imu = None
        if imu is not None:
            lo, hi = imu_latency_bounds(specs, self.imu_latency_ns)
            if lo < 0:
                raise ValueError(f"imu_latency can draw {lo} ns; a latency is not negative")
            sensor = rigs.imu(self.desc)
            delivery = sensor.delivery_cfg()
            pending = max(delivery.pending, pending_slots(delivery, math.ceil(hi), self.period_ns))
            self.imu = ImuDelivery(replace(delivery, pending=pending), e, device=self.device, seed=cfg.seed + 1)
            self.imu.reset(torch.arange(e, device=self.device), 0)
            self.imu.latency_ns.fill_(self.imu_latency_ns)
            self.imu.misalignment.copy_(torch.tensor(self.imu_mount_rad, device=self.device))  # the profile's mount
            if sensor.output_lsb is not None:  # the host decodes counts; the runtime's client does this itself
                gyro_lsb, accel_lsb = sensor.output_lsb
                self.imu.lsb.copy_(torch.tensor([gyro_lsb] * 3 + [accel_lsb] * 3, device=self.device))

        self._nominal_physics = self._read_physics()
        self.core.enabled_friction.copy_(self._nominal_physics["joint_friction"])
        nominal = {name: v for name, v in self._nominal_physics.items()} | self._device_nominal()
        self._ratio = nominal["joint_friction_ratio"]
        self._tilt_angle = nominal["load_tilt_angle"].clone() if self.tilts else None  # [E, T], the realized values
        self._tilt_load = nominal["load_tilt_saturation_load"].clone() if self.tilts else None
        used = {s.param for s in specs}
        if any(s.param == "latency" and s.op == "scale" for s in specs) and "command_path" not in self.profile["devices"]:
            raise ValueError(f"{cfg.robot}: scaling latency needs the profile's devices.command_path")
        if "imu_latency" in used:
            if self.imu is None:
                raise ValueError("randomizing imu_latency needs the IMU")
            if any(s.param == "imu_latency" and s.op == "scale" for s in specs) and "imu_path" not in self.profile["devices"]:
                raise ValueError(f"{cfg.robot}: scaling imu_latency needs the profile's devices.imu_path")
        if "imu_drop_probability" in used and self.imu is None:
            raise ValueError("randomizing imu_drop_probability needs the IMU")
        if used & {"ankle_spring_stiffness", "ankle_spring_damping"} and not self.springs:
            raise ValueError("randomizing ankle_spring_* needs an asset built with ankle compliance")
        if used & {"joint_give_stiffness", "joint_give_damping"} and not self.gives:
            raise ValueError("randomizing joint_give_* needs an asset built with joint give")
        if used & {"load_tilt_angle", "load_tilt_saturation_load"} and not self.tilts:
            raise ValueError("randomizing load_tilt_* needs an asset built with load tilt")
        if "load_tilt_saturation_load" in used and not tilt_load_floor(
                specs, float(nominal["load_tilt_saturation_load"].min())) > 0:
            raise ValueError("load_tilt_saturation_load must stay positive: the specs can draw it to zero or below")
        if "joint_give_play" in used and not self.gives:
            raise ValueError("randomizing joint_give_play needs an asset built with joint give")
        if "ankle_spring_play" in used and not self.springs:
            raise ValueError("randomizing ankle_spring_play needs an asset built with ankle compliance")
        if used & {"ankle_pitch_play", "ankle_pitch_stiffness", "ankle_roll_stiffness"} and not self.springs:
            raise ValueError("randomizing ankle_pitch_play and the ankle's mode stiffness needs an asset built with "
                             "ankle compliance")
        for name, column in (("ankle_pitch_stiffness", 0), ("ankle_roll_stiffness", 1)):
            if name in used and not bool(torch.isfinite(self._mode_stiffness_nominal[:, :, column]).all()):
                raise ValueError(f"randomizing {name} needs its nominal: physics.ankle_compliance."
                                 f"{name.removeprefix('ankle_').replace('_stiffness', '')}_stiffness_nm_per_rad")
        for s in specs:
            if s.param in ("joint_give_play", "ankle_spring_play", "ankle_pitch_play", "ankle_pitch_stiffness",
                           "ankle_roll_stiffness") and s.op == "set" and s.range[0] < 0:
                raise ValueError(f"{s.param}: a play or a stiffness is not negative")
        self._pitch_on = self._pitch_on or bool(used & {"ankle_pitch_play", "ankle_pitch_stiffness", "ankle_roll_stiffness"})
        if self._pitch_on and "ankle_spring_play" in used:
            raise ValueError("the ankle's mode play and stiffness and ankle_spring_play drive the same springs' targets: "
                             "use one")
        self._has_play = bool((self._play_nominal > 0).any()) or self._pitch_on \
            or bool(used & {"joint_give_play", "ankle_spring_play"})
        if {"friction", "shape_friction"} <= used:
            raise ValueError("choose per-env friction or per-shape friction, not both")
        self.randomizer = Randomizer(specs, {k: v for k, v in nominal.items() if k in used},
                                     {"body": list(robot.body_names), "joint": self.core.solver_map.joint_names,
                                      "drive": self.drives, "crank": [d for d in self.cranks if d in self.springs],
                                      "give": self.give_joints, "tilt": self.tilt_joints,
                                      "ankle": self.pitch_joints,
                                      "shape": [f"shape_{i}" for i in range(nominal.get("shape_friction", torch.empty(e, 0)).shape[1])]},
                                     num_envs=e, device=self.device, seed=cfg.seed, level=cfg.level)
        from humanoid_sim.physics.crank_stops import StopSolref, check_crank_stops, kamino_crank_stops
        from humanoid_sim.physics.isaaclab import (
            apply_heightfield_base,
            apply_joint_limits,
            apply_loop_closure,
            running_solver,
        )

        if used & {"friction", "shape_friction"} and physics_manager is None:
            raise ValueError("randomizing friction needs the physics manager (env.sim.physics_manager)")
        self._solver = running_solver()
        self._contact_knobs(used)
        check_crank_stops(cfg.robot, self.profile["physics"])
        apply_joint_limits(self.profile["physics"])
        apply_loop_closure(self.profile["physics"])
        apply_heightfield_base(self.profile["physics"])
        from humanoid_sim.physics.contact_capacity import contact_capacity_guard

        self._contact_capacity = contact_capacity_guard(self.profile["physics"], e, self.device,
                                                         strict=not cfg.flag_contact_overflow)
        if used & {"crank_stop_stiffness", "crank_stop_damping"}:
            if self._solver == "kamino":
                self._kamino_stops = kamino_crank_stops(robot, self.desc, self.profile["physics"], self.period_ns / NS_PER_S,
                                                        require=True)
            else:
                self._stops = StopSolref(robot, physics_manager.get_model(), self.desc, e)
                self._stops_solref0 = self._stops.read()
        elif self._solver == "kamino":  # soft stops the profile asked for, or a SimCore's, whose knobs stay nominal
            self._kamino_stops = kamino_crank_stops(robot, self.desc, self.profile["physics"], self.period_ns / NS_PER_S)
        self._write_physics()
        self._write_device(torch.arange(e, device=self.device))
        self._drive_graph = None
        self._imu_graph = None
        if cfg.cuda_graph:
            from humanoid_sim.train.drive_step import DriveStepGraph

            self._drive_graph = DriveStepGraph(self.core, *self.solver_state(), compile=cfg.compile)
            if self.imu is not None:
                from humanoid_sim.train.imu_step import ImuStepGraph

                self._imu_graph = ImuStepGraph(self.imu, self.period_ns, compile=cfg.compile)

    # -- randomization ----------------------------------------------------------------------------

    def _read_physics(self) -> dict[str, torch.Tensor]:
        data, ids = self.robot.data, self.solver_joint_ids
        out = {
            "body_mass": data.body_mass.torch.clone(),
            "body_com": torch.zeros_like(data.body_com_pos_b.torch),
            "body_inertia": torch.ones_like(data.body_mass.torch),
            "joint_armature": data.joint_armature.torch[:, ids].clone(),
            "joint_friction": data.joint_friction_coeff.torch[:, ids].clone(),
            "joint_damping": data.joint_viscous_friction_coeff.torch[:, ids].clone(),
        }
        self._com0 = data.body_com_pos_b.torch.clone()
        self._inertia0 = data.body_inertia.torch.clone()
        if self._physics_manager is not None:
            mu = self._shape_friction()
            out["friction"] = mu[:, :1].clone()
            out["shape_friction"] = mu.clone()
            out["restitution"] = self._shape_restitution()[:, :1].clone()
        out["crank_stop_stiffness"] = torch.ones(self.num_envs, 1, device=self.device)
        out["crank_stop_damping"] = torch.ones(self.num_envs, 1, device=self.device)
        if self.springs:  # the gains the scene spawned the springs with (the profile's physics.ankle_compliance)
            out["ankle_spring_stiffness"] = data.joint_stiffness.torch[:, self.spring_ids].clone()
            out["ankle_spring_damping"] = data.joint_damping.torch[:, self.spring_ids].clone()
        if self.gives:  # likewise: the gains joint give spawned with (the profile's physics.joint_give, or the description)
            out["joint_give_stiffness"] = data.joint_stiffness.torch[:, self.give_ids].clone()
            out["joint_give_damping"] = data.joint_damping.torch[:, self.give_ids].clone()
        return out

    def _tilt_sole_contacts(self, contacts) -> torch.Tensor:
        """Each load-tilt joint's sole body in the contact sensor's bodies ``[T]``: the sole of the leg whose chain the
        joint is on, whose vertical contact force drives its tilt."""
        if not self.tilts:
            return torch.zeros(0, dtype=torch.long, device=self.device)
        if contacts is None:
            raise ValueError("an asset with load tilt needs the contact sensor (the scene's contacts): the tilt follows "
                             "the sole's vertical load")
        from humanoid_sim.transmissions.compliance import tilt_legs

        legs = tilt_legs(self.desc, self.profile)
        names = [n.rsplit("/", 1)[-1] for n in contacts.sensor_names]
        return torch.tensor([names.index(legs[n]) for n in self.tilt_joints], device=self.device, dtype=torch.long)

    def _tilt_nominal(self) -> dict[str, torch.Tensor]:
        """The profile's ``physics.load_tilt`` angle and saturation load per env and tilt joint."""
        block = self.profile["physics"].get("load_tilt") or {}
        out = {}
        for key, name, default in (("angle_rad", "load_tilt_angle", 0.0), ("saturation_load_n", "load_tilt_saturation_load",
                                                                            None)):
            v = block.get(key)
            vals = [v.get(n) if isinstance(v, dict) else v for n in self.tilt_joints]
            vals = [default if x is None else x for x in vals]
            if any(x is None or not math.isfinite(float(x)) for x in vals):
                raise ValueError(f"an asset with load tilt needs physics.load_tilt.{key} for {self.tilt_joints}")
            if key == "saturation_load_n" and any(float(x) <= 0 for x in vals):
                raise ValueError("physics.load_tilt.saturation_load_n must be positive")
            out[name] = torch.tensor([float(x) for x in vals], device=self.device).expand(self.num_envs, -1).clone()
        return out

    def _device_nominal(self) -> dict[str, torch.Tensor]:
        e, d = self.num_envs, len(self.drives)
        ones = torch.ones(e, d, device=self.device)
        zeros3 = torch.zeros(e, 3, device=self.device)
        mount = torch.tensor(self.imu_mount_rad, device=self.device)
        static = self._nominal_physics["joint_friction"][0]
        dynamic = torch.tensor([self.desc.joints[n].dynamic_friction if n in self.desc.joints else 0.0
                                for n in self.core.solver_map.joint_names], device=self.device)
        ratio = torch.where(static > 0, dynamic / static.clamp(min=1e-12), torch.ones_like(static))
        tilt = self._tilt_nominal() if self.tilts else {}
        return {**tilt, "drive_stiffness": ones, "drive_damping": ones.clone(), "torque_limit": ones.clone(),
                "latency": (self.command_latency_ns / NS_PER_S).to(ones.dtype).expand(e, -1).clone(),
                "encoder_offset": torch.zeros_like(ones),
                "joint_friction_ratio": ratio.expand(e, -1).clone(),
                "imu_gyro_bias": zeros3, "imu_accel_bias": zeros3.clone(),
                "imu_misalignment": mount.expand(e, -1).clone(),
                "imu_latency": torch.full((e, 1), self.imu_latency_ns / NS_PER_S, device=self.device),
                "imu_drop_probability": torch.full(
                    (e, 1), self.imu.cfg.drop_probability if self.imu is not None else 0.0, device=self.device),
                **self._play_nominal_by_param()}

    def _shape_friction(self) -> torch.Tensor:
        import warp as wp

        model = self._physics_manager.get_model()
        return wp.to_torch(self.robot._root_view.get_attribute("shape_material_mu", model)[:, 0])

    def _shape_restitution(self) -> torch.Tensor:
        import warp as wp

        model = self._physics_manager.get_model()
        return wp.to_torch(self.robot._root_view.get_attribute("shape_material_restitution", model)[:, 0])

    def _contact_knobs(self, used: set[str]) -> None:
        """Raise unless the running solver can randomize the contact and stop parameters the specs use."""
        knobs = used & ({"restitution"} | ({"crank_stop_stiffness", "crank_stop_damping"} if self._solver != "kamino"
                                           else set()))
        if knobs and self._physics_manager is None:
            raise ValueError(f"randomizing {sorted(knobs)} needs the physics manager (env.sim.physics_manager)")
        if "restitution" in used and self._solver != "kamino":
            raise ValueError(f"{self._solver} has no contact restitution (MuJoCo's contacts do not bounce); "
                             "randomizing restitution needs Kamino")
        if used & {"crank_stop_stiffness", "crank_stop_damping"}:
            from humanoid_sim.physics.crank_stops import check_stop_solref_support

            check_stop_solref_support(self.cfg.robot, self.profile["physics"], self._solver)

    def _write_physics(self) -> None:
        """Write every randomized solver parameter, all envs (startup and level changes only)."""
        v, r = self.randomizer.values, self.robot
        if self._solver == "kamino":
            # Kamino cannot switch a DoF's armature, damping or friction on or off without being rebuilt.
            for name in ("joint_armature", "joint_friction", "joint_damping"):
                if name in v:
                    nominal = self._nominal_physics[name]
                    if bool(((v[name] < 0) | ((v[name] == 0) != (nominal == 0))).any()):
                        raise ValueError(f"Kamino requires {name} to preserve the nominal zero/nonzero structure")
        for name, gain in (("ankle_spring_stiffness", "stiffness"), ("ankle_spring_damping", "damping")):
            if name in v:
                # Positive always: a zero gain is a different joint structure for Kamino (and no linkage at all).
                if not bool((v[name] > 0).all()):
                    raise ValueError(f"{name} must be positive")
                getattr(r, f"write_joint_{gain}_to_sim_index")(**{gain: v[name].float()}, joint_ids=self.spring_ids)
        for name, gain in (("joint_give_stiffness", "stiffness"), ("joint_give_damping", "damping")):
            if name in v:
                if not bool((v[name] > 0).all()):
                    raise ValueError(f"{name} must be positive")
                getattr(r, f"write_joint_{gain}_to_sim_index")(**{gain: v[name].float()}, joint_ids=self.give_ids)
        if "body_mass" in v:
            r.set_masses_index(masses=v["body_mass"])
        if "body_mass" in v or "body_inertia" in v:
            scale = torch.ones_like(self._nominal_physics["body_mass"])
            if "body_mass" in v:
                scale = v["body_mass"] / self._nominal_physics["body_mass"].clamp(min=1e-9)
            if "body_inertia" in v:
                scale = scale * v["body_inertia"]
            r.set_inertias_index(inertias=self._inertia0 * scale.unsqueeze(-1))
        if "body_com" in v:
            r.set_coms_index(coms=self._com0 + v["body_com"])
        if "joint_armature" in v:
            r.write_joint_armature_to_sim_index(armature=v["joint_armature"], joint_ids=self.solver_joint_ids)
        if "joint_friction" in v:
            r.write_joint_friction_coefficient_to_sim_index(joint_friction_coeff=v["joint_friction"],
                                                            joint_ids=self.solver_joint_ids)
            self.core.enabled_friction.copy_(v["joint_friction"])
            self.core.friction_changed = True  # the off drives' joints take their back-drive torque again
        if "joint_damping" in v:
            r.write_joint_viscous_friction_coefficient_to_sim_index(joint_viscous_friction_coeff=v["joint_damping"],
                                                                    joint_ids=self.solver_joint_ids)
        if "friction" in v or "shape_friction" in v:
            from newton import ModelFlags

            mu = self._shape_friction()
            mu[:] = v["shape_friction" if "shape_friction" in v else "friction"].to(mu.dtype)
            self._physics_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
        if "restitution" in v:
            from newton import ModelFlags

            if not bool(((v["restitution"] >= 0) & (v["restitution"] <= 1)).all()):
                raise ValueError("restitution must be in [0, 1]")
            bounce = self._shape_restitution()
            bounce[:] = v["restitution"].to(bounce.dtype)
            self._physics_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
        if self._kamino_stops is not None:
            self._kamino_stops.set_scales(v.get("crank_stop_stiffness"), v.get("crank_stop_damping"))
        if self._stops is not None:
            ones = torch.ones_like(self._nominal_physics["crank_stop_stiffness"])
            self._stops.write(scaled_solref(self._stops_solref0, v.get("crank_stop_stiffness", ones),
                                            v.get("crank_stop_damping", ones)))
            self._physics_manager.add_model_change(self._stops.flag)
        # Each drive's own-side inertia (its 1:1 joint's armature) for the shaped step's check (PlantCore.step_warnings).
        self.core.set_drive_inertia(r.data.joint_armature.torch[:, self.solver_joint_ids])

    def _write_device(self, env_ids: torch.Tensor) -> None:
        v, bank = self.randomizer.values, self.core.bank
        for name, target in (("drive_stiffness", bank.p_scale), ("drive_damping", bank.d_scale),
                             ("torque_limit", bank.torque_scale), ("encoder_offset", bank.position_offset)):
            if name in v:
                target[env_ids] = v[name][env_ids].to(target.dtype)
        if "latency" in v:
            self.latency_ns[env_ids] = (v["latency"][env_ids] * NS_PER_S).round().to(torch.int64)
        if len(self.lash_ids):
            self.play_rad[env_ids] = self._play_nominal[env_ids]
            for name, cols in self._play_columns.items():
                if name in v:
                    self.play_rad[env_ids, cols[0]:cols[1]] = v[name][env_ids].to(self.play_rad.dtype)
            self.pitch_play_rad[env_ids] = self._pitch_play_nominal[env_ids]
            if "ankle_pitch_play" in v:
                self.pitch_play_rad[env_ids] = v["ankle_pitch_play"][env_ids].to(self.pitch_play_rad.dtype)
            self.mode_stiffness[env_ids] = self._mode_stiffness_nominal[env_ids]
            for name, column in (("ankle_pitch_stiffness", 0), ("ankle_roll_stiffness", 1)):
                if name in v:
                    self.mode_stiffness[env_ids, :, column] = v[name][env_ids].to(self.mode_stiffness.dtype)
        if "joint_friction_ratio" in v or "joint_friction" in v:
            # The relief follows the static friction in the solver, randomized or not.
            static = v.get("joint_friction", self._nominal_physics["joint_friction"])[env_ids]
            ratio = v["joint_friction_ratio"][env_ids] if "joint_friction_ratio" in v else self._ratio[env_ids]
            relief = self.core.friction_relief
            relief[env_ids] = (static * (1 - ratio.clamp(0, 1))).to(relief.dtype)
        if self.tilts:
            for name, target in (("load_tilt_angle", self._tilt_angle), ("load_tilt_saturation_load", self._tilt_load)):
                if name in v:
                    target[env_ids] = v[name][env_ids].to(target.dtype)
        if self.imu is not None:
            for name, target in (("imu_gyro_bias", self.imu.gyro_bias), ("imu_accel_bias", self.imu.accel_bias),
                                 ("imu_misalignment", self.imu.misalignment)):
                if name in v:
                    target[env_ids] = v[name][env_ids].to(target.dtype)
            if "imu_latency" in v:
                self.imu.latency_ns[env_ids] = (v["imu_latency"][env_ids, 0] * NS_PER_S).round().to(torch.int64)
            if "imu_drop_probability" in v:
                p = v["imu_drop_probability"][env_ids, 0]
                if not bool(((p >= 0) & (p <= 1)).all()):
                    raise ValueError("imu_drop_probability must be in [0, 1]")
                self.imu.drop_probability[env_ids] = p.to(self.imu.drop_probability.dtype)

    # -- joint give and crank spring: play and the drive's closing on the link -----------------------

    def _init_lash(self) -> None:
        """The give joints' and crank springs' play and the drive-frame map of the link: ``lash_ids`` are the solver ids
        of the give joints then the crank springs (the springs the plant moves the target of), ``play_rad`` their
        realized half play ``[E, G + C]`` (the profile's, per joint or crank, else none, and what the randomization
        draws), ``link_feedback`` whether the drive closes on the link (``physics.link_feedback``)."""
        e, dev = self.num_envs, self.device
        physics = self.profile["physics"]
        self.lash_ids = torch.cat([self.give_ids, self.spring_ids])
        g, c = len(self.give_ids), len(self.spring_ids)
        knob = physics.get("link_feedback", False)
        if isinstance(knob, dict):
            if set(knob) - {"joint_give", "ankle_compliance"} or not all(isinstance(v, bool) for v in knob.values()):
                raise ValueError("physics.link_feedback: a boolean, or booleans for joint_give and ankle_compliance, "
                                 f"not {knob!r}")
            closes = [bool(knob.get("joint_give", False))] * g + [bool(knob.get("ankle_compliance", False))] * c
        elif isinstance(knob, bool):
            closes = [knob] * (g + c)
        else:
            raise ValueError(f"physics.link_feedback: a boolean or a mapping, not {knob!r}")
        self.link_feedback = any(closes)
        self._link_closes = torch.tensor(closes, device=dev, dtype=torch.float32)  # [G + C] which springs the drive closes on
        cranks = [d for d in self.cranks if d in self.springs]
        by_joint = {d.joints[0]: n for n, d in self.desc.drives.items() if d.crank is None and len(d.joints) == 1}
        self._link_drive = torch.tensor([self.drives.index(by_joint[j]) for j in self.give_joints]
                                        + [self.drives.index(d) for d in cranks], device=dev, dtype=torch.long)
        self._link_sign = torch.tensor([float(self.desc.drives[by_joint[j]].sign) for j in self.give_joints]
                                       + [float(self.desc.drives[d].sign) for d in cranks], device=dev)
        self._link = torch.zeros(e, len(self.drives), device=dev)

        def nominal(block: str, names: list[str], key: str = "play_rad") -> torch.Tensor:
            knob = (physics.get(block) or {}).get(key)
            out = []
            for n in names:
                v = knob.get(n) if isinstance(knob, dict) else knob
                v = 0.0 if v is None else float(v)
                if not math.isfinite(v) or v < 0:
                    raise ValueError(f"physics.{block}.{key} needs a non-negative value for {n}, not {v!r}")
                out.append(v)
            return torch.tensor(out, device=dev, dtype=torch.float32)

        self._play_nominal = (torch.cat([nominal("joint_give", self.give_joints), nominal("ankle_compliance", cranks)])
                              .expand(e, -1).clone())
        self.play_rad = self._play_nominal.clone()
        self._play_columns = {"joint_give_play": (0, g), "ankle_spring_play": (g, g + c)}
        self._lash_dt_s = self.period_ns / NS_PER_S
        self._init_pitch_lash(cranks, nominal)

    def _init_pitch_lash(self, cranks: list[str], nominal) -> None:
        """The ankle's modes (transmissions/compliance.py, Pitch lash and the ankle's modes): for each ankle linkage whose
        two crank springs the asset has, ``J⁻¹`` and ``J`` at the standing pose, the two springs' places among the crank
        springs and their drive signs, the squares of ``J``'s columns summed (the foot's stiffness per unit crank
        stiffness), the half play ``pitch_play_rad`` ``[E, A]`` (the profile's ``physics.ankle_compliance.pitch_play_rad``,
        a number or a mapping by pitch hinge, else none, and what ``ankle_pitch_play`` draws) and the wanted stiffness of
        the foot's pitch and roll ``mode_stiffness`` ``[E, A, 2]`` (the profile's ``pitch_stiffness_nm_per_rad`` and
        ``roll_stiffness_nm_per_rad``, else infinite: the springs' own; what ``ankle_pitch_stiffness`` and
        ``ankle_roll_stiffness`` draw)."""
        e, dev = self.num_envs, self.device
        linkages = [lk for lk in self.desc.linkages if lk.upper in cranks and lk.lower in cranks]
        self.pitch_joints = [lk.joints[0] for lk in linkages]
        a = len(linkages)
        inverses, jacobians = [], []
        for lk in linkages:
            q0 = torch.tensor([self.desc.joints[n].standing_offset_rad for n in lk.joints], dtype=torch.float64)
            jac = self.desc.ankle_transmission(lk.side, dtype=torch.float64).jacobian(q0)
            inverses.append(torch.linalg.inv(jac))
            jacobians.append(jac)
        shape = (a, 2)

        def stack(items, *tail):
            return (torch.stack(items) if a else torch.zeros((0, *tail), dtype=torch.float64)).to(dev, torch.float32)

        self._mode_row, self._mode_column = stack(inverses, 2, 2), stack(jacobians, 2, 2)
        self._mode_sumsq = self._mode_column.square().sum(1)  # [A, 2]
        self._mode_cols = torch.tensor([[cranks.index(lk.upper), cranks.index(lk.lower)] for lk in linkages],
                                       device=dev, dtype=torch.long).reshape(shape)
        self._mode_sign = torch.tensor([[float(self.desc.drives[lk.upper].sign), float(self.desc.drives[lk.lower].sign)]
                                        for lk in linkages], device=dev).reshape(shape)
        self._pitch_play_nominal = nominal("ankle_compliance", self.pitch_joints, "pitch_play_rad").expand(e, -1).clone()
        self.pitch_play_rad = self._pitch_play_nominal.clone()
        knobs = self.profile["physics"].get("ankle_compliance") or {}
        columns = []
        for key in ("pitch_stiffness_nm_per_rad", "roll_stiffness_nm_per_rad"):
            knob = knobs.get(key)
            values = []
            for n in self.pitch_joints:
                v = knob.get(n) if isinstance(knob, dict) else knob
                v = math.inf if v is None else float(v)
                if not v > 0:
                    raise ValueError(f"physics.ankle_compliance.{key} needs a positive value for {n}, not {v!r}")
                values.append(v)
            columns.append(torch.tensor(values, device=dev, dtype=torch.float32))
        self._mode_stiffness_nominal = torch.stack(columns, -1).expand(e, a, 2).clone() if a else torch.zeros(e, 0, 2,
                                                                                                          device=dev)
        self.mode_stiffness = self._mode_stiffness_nominal.clone()
        self._pitch_on = bool((self._pitch_play_nominal > 0).any()) or bool(torch.isfinite(self._mode_stiffness_nominal).any())
        if self._pitch_on and bool((self._play_nominal[:, len(self.give_ids):] > 0).any()):
            raise ValueError("physics.ankle_compliance.pitch_play_rad and the mode stiffness drive the same springs' "
                             "targets as play_rad: use one")

    def _play_nominal_by_param(self) -> dict[str, torch.Tensor]:
        """The nominal play per randomizable parameter ``[E, G]`` and ``[E, C]``."""
        columns = getattr(self, "_play_columns", {})  # a plant without give or springs (a test's recorder) has none
        out = {name: self._play_nominal[:, a:b].clone() for name, (a, b) in columns.items() if b > a}
        if len(self.pitch_joints):
            out["ankle_pitch_play"] = self._pitch_play_nominal.clone()
            for name, column in (("ankle_pitch_stiffness", 0), ("ankle_roll_stiffness", 1)):
                nominal = self._mode_stiffness_nominal[:, :, column]
                if bool(torch.isfinite(nominal).all()):
                    out[name] = nominal.clone()
        return out

    def _link_offset(self) -> torch.Tensor | None:
        """The link's angle past the drive's reading, drive frame ``[E, D]`` (zero for drives without give), when the
        drive closes on the link (``physics.link_feedback``); else None: it closes on its own side."""
        if not self.link_feedback or not len(self.lash_ids):
            return None
        from humanoid_sim.transmissions.compliance import link_offset

        self._link.zero_()
        self._link[:, self._link_drive] = (link_offset(self._link_sign, self.robot.data.joint_pos.torch[:, self.lash_ids])
                                           * self._link_closes)
        return self._link

    def _lash_targets(self) -> None:
        """The give joints' and crank springs' PD targets for the coming step, from the link's state: the play's clip
        (:func:`~humanoid_sim.transmissions.compliance.lash_target`), written into the step's targets; then the crank
        springs of an ankle with pitch play or mode stiffness get theirs from the foot's pitch and roll
        (:func:`~humanoid_sim.transmissions.compliance.ankle_mode_target`)."""
        if not len(self.lash_ids) or not self._has_play:
            return
        from humanoid_sim.transmissions.compliance import ankle_mode_target, lash_target

        data = self.robot.data
        self._targets[:, self.lash_ids] = lash_target(
            data.joint_pos.torch[:, self.lash_ids], data.joint_vel.torch[:, self.lash_ids], self.play_rad,
            self._lash_dt_s).to(self._targets.dtype)
        if self._pitch_on:
            cols, sign = self._mode_cols, self._mode_sign
            theta = data.joint_pos.torch[:, self.spring_ids][:, cols] * sign  # [E, A, 2], the drive frame
            rate = data.joint_vel.torch[:, self.spring_ids][:, cols] * sign
            k = data.joint_stiffness.torch[:, self.spring_ids][:, cols].mean(-1)  # the ankle's two springs share it
            share = (self.mode_stiffness / (k.unsqueeze(-1) * self._mode_sumsq)).clamp(max=1.0)
            target = ankle_mode_target(self._mode_row, self._mode_column, theta, rate, self.pitch_play_rad, share,
                                       self._lash_dt_s) * sign
            self._targets[:, self.spring_ids[cols].reshape(-1)] = target.reshape(self.num_envs, -1).to(
                self._targets.dtype)

    def attach_log(self, log) -> None:
        """Log signals into ``log`` (a :class:`~humanoid_sim.signals.log.SignalLog`) from now on."""
        self._log = log

    def log(self, name: str, value: torch.Tensor, *, envs=(0,), group: str = "signals") -> None:
        """Log ``value`` (``[E]`` or ``[E, ...]``) of ``envs`` as ``/sim/{env}/{group}/{name}`` at the plant time."""
        if getattr(self, "_log", None) is None:
            raise RuntimeError("no signal log attached (RobotPlant.attach_log)")
        self._log.at(self.t_ns)
        self._log.log(name, value.detach().float().cpu().numpy(), group=group, envs=envs)

    def params(self) -> dict[str, torch.Tensor]:
        """Realized randomized parameters per env (units: :data:`~humanoid_sim.randomization.PARAMS`)."""
        return self.randomizer.values

    def set_level(self, level: float) -> None:
        """Redraw everything at ``level`` and write it (solver parameters too: expensive, keep rare)."""
        self.randomizer.set_level(level)
        self._write_physics()
        every = torch.arange(self.num_envs, device=self.device)
        self._write_device(every)
        self.core.refresh_solver_gains(every)  # solver gains "demand": the redrawn gain scales

    # -- demands and stepping ---------------------------------------------------------------------

    def submit(self, demand: DriveDemand, sent_ns: torch.Tensor, env_mask: torch.Tensor | None = None) -> None:
        """Demands ``[E, D]`` sent at ``sent_ns`` ``[E]``; each drive applies them after the latency before it and its
        own delay."""
        arrival = command_arrival_ns(sent_ns, self.latency_ns, self.drive_delay_ns, self.command_jitter_ns,
                                     self._jitter_generator)
        self.core.submit(demand, arrival, env_mask)

    def joint_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        data = self.robot.data
        return data.joint_pos.torch[:, self.joint_ids], data.joint_vel.torch[:, self.joint_ids]

    def solver_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        data = self.robot.data
        return data.joint_pos.torch[:, self.solver_joint_ids], data.joint_vel.torch[:, self.solver_joint_ids]

    def write_joint_state(self, env_ids: torch.Tensor, q: torch.Tensor, qd: torch.Tensor) -> None:
        """Write semantic body state, closing every native rod before physics resumes."""
        if self.native_state is None:
            self.robot.write_joint_state_to_sim_index(position=q, velocity=qd, joint_ids=self.joint_ids,
                                                      env_ids=env_ids)
            return
        values, rates = self.native_state.dofs(q, qd)
        names = list(values)
        if self._native_ids is None:  # a host-to-device copy, kept out of the steady-state reset
            self._native_ids = torch.tensor([self.robot.joint_names.index(n) for n in names], device=self.device)
        ids = self._native_ids
        self.robot.write_joint_state_to_sim_index(
            position=torch.stack([values[n] for n in names], -1).to(q.dtype),
            velocity=torch.stack([rates[n] for n in names], -1).to(qd.dtype), joint_ids=ids, env_ids=env_ids)
        relaxed = torch.cat([self.spring_ids, self.give_ids, self.tilt_ids])
        if len(relaxed):  # crank springs, joint give and load tilt relaxed: the linkage closes as the rigid one does
            zero = torch.zeros(len(env_ids), len(relaxed), device=self.device, dtype=q.dtype)
            self.robot.write_joint_state_to_sim_index(position=zero, velocity=zero, joint_ids=relaxed,
                                                      env_ids=env_ids)

    def _write_solver_gains(self) -> None:
        """Write the solver PD gains (:attr:`PlantCore.k0`, ``d0``, every env's actuated joints) if a reset changed
        them (solver gains ``"demand"``): once per reset, outside the drive graph, before the next physics step."""
        core = self.core
        if not core.solver_gains_changed:
            return
        core.solver_gains_changed = False
        a = core.actuated
        ids = self.solver_joint_ids[a]
        self.robot.write_joint_stiffness_to_sim_index(stiffness=core.k0[:, a].float(), joint_ids=ids)
        self.robot.write_joint_damping_to_sim_index(damping=core.d0[:, a].float(), joint_ids=ids)

    def _write_friction(self) -> None:
        """Write the back-drive joints' solver friction (:meth:`PlantCore.joint_friction`) if a reset or a demand
        changed it: once per submit, outside the drive graph."""
        core = self.core
        if not core.friction_changed:
            return
        core.friction_changed = False
        j = core.backdrive_joints
        if len(j):
            self.robot.write_joint_friction_coefficient_to_sim_index(
                joint_friction_coeff=core.joint_friction()[:, j].float(), joint_ids=self.solver_joint_ids[j])

    def pre_physics(self) -> None:
        """Before each physics step: sample sensors at the step start, run the drives, write the targets, apply
        the gantry rope."""
        if self._contact_capacity is not None:
            self._contact_capacity.check()
        q, qd = self.solver_state()
        link = self._link_offset()
        if self._drive_graph is None:
            fb = self.core.feedback(q, qd, link)
        else:
            # The graph snapshots the preceding drive output before advancing the bank.
            # Sensor delivery uses a separate graph with its own registered RNG.
            target, fb = self._drive_graph.step(self.t_ns, q, qd, link)
        self._push_history(self._sample(fb))
        if self.imu is not None:
            data = self.imu_sensor.data
            delivery = self.imu if self._imu_graph is None else self._imu_graph
            delivery.step(self.t_ns, data.ang_vel_b.torch, data.lin_acc_b.torch)
        if self._drive_graph is None:
            target = self.core.pre_physics(self.t_ns, q, qd, self.core.post_state)  # feedback converted q above
        self._targets[:, self.solver_joint_ids] = target.to(self._targets.dtype)
        if len(self.tilt_ids):
            # The law of the sole's vertical load at the step start, plus the drive's torque through the joint over the
            # joint's stiffness (which the joint would otherwise give by that much): the tilt is the law.
            load = self.contacts.data.net_forces_w.torch[:, self._tilt_soles, 2]
            through = fb.applied_torque_nm[:, self._tilt_drives] * self._tilt_sign
            self._targets[:, self.tilt_ids] = (load_tilt(load, self._tilt_angle, self._tilt_load)
                                               + through / self._tilt_k).to(self._targets.dtype)
        self._lash_targets()
        tc = self.robot.actuators.target_command
        tc.set_position_index(value=self._targets)
        tc.set_velocity_index(value=torch.zeros_like(self._targets))
        effort = torch.zeros_like(self._targets)
        effort[:, self.solver_joint_ids] = self.core.passive_effort.to(effort.dtype)
        tc.set_effort_index(value=effort)
        self._write_friction()
        self._write_solver_gains()
        self.gantry.apply(self.t_ns)
        if self._kamino_stops is not None:
            self._kamino_stops.apply()
        self.t_ns += self.period_ns

    def _push_history(self, fb: DriveFeedback) -> None:
        h = self._hist
        for name in ("position_rad", "velocity_rad_s", "applied_torque_nm", "demanded_torque_nm"):
            buf = getattr(h, name)
            setattr(h, name, torch.cat([getattr(fb, name).unsqueeze(1), buf[:, :-1]], dim=1))
        self._hist_ns = torch.cat([torch.full_like(self._hist_ns[:, :1], self.t_ns), self._hist_ns[:, :-1]], dim=1)

    # -- outputs ----------------------------------------------------------------------------------

    def _with_offset(self, fb: DriveFeedback, offset: torch.Tensor) -> DriveFeedback:
        return DriveFeedback(fb.position_rad + offset, fb.velocity_rad_s, fb.applied_torque_nm, fb.demanded_torque_nm)

    def _sample(self, fb: DriveFeedback) -> DriveFeedback:
        """The physical feedback ``fb`` at the plant time as the host reads it: the drive's offset included, reported
        (quantized, with its noise) and then held between the drive's samples. The sample is taken by the first call
        at a plant time that finds one due (the end of one step is the start of the next, so :meth:`measured` and
        the next :meth:`pre_physics` meet at the same time); a later call at that time returns it."""
        fb = self._with_offset(fb, self.core.bank.position_offset)
        if self.reporting is not None:
            fb = self.reporting.report(fb)
        if self.sampler is not None:
            fb = self.sampler.step(self.t_ns, fb)
        return fb

    def measured(self) -> Measured:
        q, qd = self.solver_state()
        drive = self._sample(self.core.feedback(q, qd, self._link_offset()))
        return Measured(drive, replace(self._hist), self._hist_ns, self.imu.samples if self.imu is not None else None)

    def truth(self) -> Truth:
        q, qd = self.joint_state()
        data = self.robot.data
        forces = self.contacts.data.net_forces_w.torch if self.contacts is not None else None
        spring = None
        if len(self.spring_ids):
            spring = data.joint_pos.torch[:, self.spring_ids] * self._spring_sign
        give = data.joint_pos.torch[:, self.give_ids] if len(self.give_ids) else None
        tilt = data.joint_pos.torch[:, self.tilt_ids] if len(self.tilt_ids) else None
        return Truth(q, qd, data.root_link_pose_w.torch, data.root_com_vel_w.torch[:, :3],
                     data.root_com_ang_vel_b.torch, self.core.feedback(*self.solver_state(), self._link_offset()), forces, spring,
                     give, tilt)

    # -- reset ------------------------------------------------------------------------------------

    def reset(self, env_ids: torch.Tensor, *, joint_pos: torch.Tensor | None = None,
              joint_vel: torch.Tensor | None = None, root_pose: torch.Tensor | None = None,
              root_vel: torch.Tensor | None = None, demand: DriveDemand | None = None,
              write_state: bool = True) -> None:
        """Reset ``env_ids``: state (description joint order; root pose xyzw, world), drives off (or
        ``demand`` in force), sensors empty, device parameters redrawn. ``write_state=False`` leaves the joint state
        to a caller that writes it (:meth:`write_joint_state`) after the reset, before physics resumes, from the
        device parameters the reset draws: the native rods close once, at that pose, rather than also here."""
        if not write_state and (joint_pos is not None or joint_vel is not None):
            raise ValueError("reset: write_state=False writes no joint_pos or joint_vel")
        r = self.robot
        if root_pose is not None:
            r.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
        if root_vel is not None:
            r.write_root_velocity_to_sim_index(root_velocity=root_vel, env_ids=env_ids)
        if joint_pos is not None or joint_vel is not None or self.native_state is not None:
            q0, qd0 = self.joint_state()
            q = q0[env_ids] if joint_pos is None else joint_pos
            qd = (qd0[env_ids] if joint_pos is None else torch.zeros_like(q)) if joint_vel is None else joint_vel
            if write_state:
                self.write_joint_state(env_ids, q, qd)
            self._targets[env_ids.unsqueeze(1), self.joint_ids.unsqueeze(0)] = q.to(self._targets.dtype)
        self.core.reset(env_ids, demand)
        self.randomizer.draw_reset(env_ids)
        self._write_device(env_ids)
        self.core.refresh_solver_gains(env_ids)  # solver gains "demand": the reset demand's at the gain scales drawn
        if self.sampler is not None:
            self.sampler.reset(env_ids)
        self._hist_ns.index_fill_(0, env_ids, -1)
        if self.imu is not None:
            self.imu.reset(env_ids, self.t_ns)


__all__ = ["PARAMS", "Measured", "RobotPlant", "TrainPlantCfg", "Truth"]
