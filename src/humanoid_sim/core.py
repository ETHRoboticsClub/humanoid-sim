"""PlantCore: everything between a drive demand and the physics solver, backend-independent.

One physics step ``[t0, t0 + period)``:

1. joint state → drive-frame state (1:1 signs, ankle crank transmission);
2. drive bank: demands in force during the step (arrival-blended) → demanded and applied drive torque;
3. drive torque → joint torque (``sign``, ankle ``Jᵀ``), plus any external joint torque (:attr:`external_torque`)
   and the sliding-friction relief (below);
4. joint torque → position target for the constant solver PD (target shaping);
5. after the solver step: drive-frame feedback (position, velocity, applied and demanded torque).

Solver gains (:attr:`PlantCfg.solver_gains`): the solver's PD runs at constant per-episode gains ``k0, d0``, written
at reset only. ``"baseline"`` (the default) keeps them at the description's ``baseline_position_gains`` for every env,
and target shaping realizes the drive's own gains on top of them, the part beyond ``k0, d0`` explicitly, held over the
step. ``"demand"`` sets each env's ``k0, d0`` at every reset to the gains of the demand the reset puts in force (times
the drive's realized ``p_scale``/``d_scale``), so the solver integrates the drive's linear PD itself (implicitly on
Kamino) and target shaping is left with what the solver PD cannot be: the torque-speed envelope and caps, arrival
blending, the external and friction-relief torques, and any gains a later demand changes to. A drive the reset demand
disables, or gives no positive stiffness and damping, keeps its baseline. :attr:`PlantCore.solver_gains_changed` tells
the front end to write ``k0, d0`` to the solver.

Target lead (:attr:`PlantCfg.target_lead`): an implicit solver PD (Kamino's row; MJWarp's ``implicitfast`` damping)
evaluates its P term at the step's end, ``k0 (target − q − dt q̇⁺)``, which for an overdamped drive is the extra damping
``k0·dt`` (at 160 N m/rad and 5 ms, 0.8 N m s/rad on the cranks' 4.2): the joint lags its demand more than the drive
does. With the lead every shaped target moves ahead by ``dt q̇`` (the step-start velocity), so the P term is the
step-start one, as the drive's own fast loop has it, and only ``−k0 dt (q̇⁺ − q̇)`` stays implicit. Meant for
``"demand"`` gains on an implicit solver; on MJWarp's ``rk4`` it is velocity feedback the explicit step must carry.

The physics backend owns stepping; this class owns no solver state. Step 1 of a step converts the state step 5
of the previous step converted, so :meth:`PlantCore.feedback` keeps the drive-frame state and
:meth:`PlantCore.pre_physics` takes it (``state``) instead of running the transmission again. Times may be 0-d
int64 device tensors (CUDA graphs).

Dynamic friction: the solver's Coulomb friction is the static one (it holds a joint at rest up to that torque). A
joint whose dynamic friction is lower gets the difference back while it slides, ``relief · tanh(q̇ / v_s)``, so
the net friction while moving is the dynamic one. :attr:`friction_relief` is ``static − dynamic`` per env and
joint (the description's by default). A joint whose 1:1 drive is off gets none: its friction is the back-drive
torque (:meth:`PlantCore.joint_friction`), which every front end writes to the solver.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import torch

from humanoid_sim.devices.bank import DriveBank, DriveOutput
from humanoid_sim.devices.demand import LAW_DISABLED, DriveDemand
from humanoid_sim.devices.envelope import TorqueSpeedEnvelope
from humanoid_sim.devices.feedback import DriveFeedback
from humanoid_sim.devices.shaping import (
    outside_stable_region,
    shaped_damping_bound,
    shaped_position_target,
    unstable_shaped_step,
)
from humanoid_sim.devices.winding import current_limits
from humanoid_sim.model.description import Description
from humanoid_sim.timing.clock import NS_PER_MS, check_period
from humanoid_sim.transmissions.drive_map import DriveJointMap, NativeDriveJointMap

# Speed below which the solver's static friction takes over from the relief (tanh scale). Modeled: the drives'
# breakaway speed is not measured.
SLIDING_VELOCITY_RAD_S = 0.02
# What the solver PD's per-episode gains follow (PlantCfg.solver_gains).
SOLVER_GAINS = ("baseline", "demand")


@dataclass
class PlantCfg:
    robot: str = "ethrc_v1"
    physics_period_ns: int = 4 * NS_PER_MS
    queue_capacity: int = 4
    output_current_limit: bool = False  # clip applied torque at the output current limit (profile devices.current)
    winding_i2t: bool = False  # limit applied torque to nominal while the winding is hot (profile devices.current)
    solver_gains: str = "baseline"  # the solver PD's per-episode gains: "baseline" or "demand" (module docstring)
    target_lead: bool = False  # move shaped targets ahead by one period of the joint's velocity (module docstring)
    device: str = "cpu"
    dtype: torch.dtype = torch.float32


class PlantCore:
    def __init__(self, desc: Description, joint_names: list[str], num_envs: int, cfg: PlantCfg | None = None, *,
                 solver_joint_names: list[str] | None = None):
        self.cfg = cfg = cfg or PlantCfg()
        check_period("physics_period_ns", cfg.physics_period_ns)
        if cfg.solver_gains not in SOLVER_GAINS:
            raise ValueError(f"solver_gains {cfg.solver_gains!r}: one of {', '.join(SOLVER_GAINS)}")
        self.desc, self.num_envs = desc, num_envs
        dev, dt = cfg.device, cfg.dtype
        self.map = DriveJointMap(desc, joint_names, device=dev, dtype=dt)
        self.solver_map = (self.map if solver_joint_names is None else
                           NativeDriveJointMap(desc, solver_joint_names, device=dev, dtype=dt))
        physical_joints = self.solver_map.joint_names
        drives = [desc.drives[n] for n in self.map.drive_names]
        self.envelope = TorqueSpeedEnvelope([desc.drive_torque_speed(d.name) for d in drives],
                                            braking=[desc.braking_limit(d.name) for d in drives], device=dev, dtype=dt)
        limit, winding = current_limits(desc, self.map.drive_names, output_current_limit=cfg.output_current_limit,
                                        winding_i2t=cfg.winding_i2t, device=dev, dtype=dt)
        self.bank = DriveBank(self.envelope, num_envs, self.map.num_drives, queue_capacity=cfg.queue_capacity,
                              current_limit_nm=limit, winding=winding, device=dev, dtype=dt)
        self.drive_stiffness = torch.tensor([d.baseline_stiffness for d in drives], device=dev, dtype=dt)
        self.drive_damping = torch.tensor([d.baseline_damping for d in drives], device=dev, dtype=dt)
        standing = torch.tensor([desc.joints[n].standing_offset_rad if n in desc.joints else 0.0
                                 for n in physical_joints], device=dev, dtype=dt)
        self._solver_standing = standing
        k0, d0 = self.solver_map.joint_space_gains(self.drive_stiffness, self.drive_damping, standing)
        # Constant per-episode solver gains [E, J], written at reset only.
        self.k0 = k0.expand(num_envs, -1).clone()
        self.d0 = d0.expand(num_envs, -1).clone()
        # The same gains in the drive frame [E, D] (realized: randomized scales included), which the gain check
        # compares a demand against: the baseline, or with solver_gains "demand" the reset demand's.
        self.solver_stiffness = self.drive_stiffness.expand(num_envs, -1).clone()
        self.solver_damping = self.drive_damping.expand(num_envs, -1).clone()
        # solver_gains "demand": per env and drive, whether the solver follows the reset demand's gains (else the
        # baseline) and those gains as demanded (before the scales).
        self._follows = torch.zeros(num_envs, self.map.num_drives, device=dev, dtype=torch.bool)
        self._follow_kp = self.solver_stiffness.clone()
        self._follow_kd = self.solver_damping.clone()
        # Host-side flag for the front end: k0, d0 changed and are due to be written to the solver (and cleared).
        self.solver_gains_changed = False
        self.actuated = self.solver_map.actuated_joints
        self._jacs: list[torch.Tensor] = []
        self.post_state: tuple | None = None
        self.last: DriveOutput | None = None
        self.gain_warnings = torch.zeros(num_envs, self.map.num_drives, device=dev, dtype=torch.bool)
        # The inertia each drive moves on its own side [E, D] (kg m², drive frame): the armature of its 1:1 solver joint
        # (crank shafts included), set by the front end (:meth:`set_drive_inertia`); inf where unknown (no check).
        self.drive_inertia = torch.full((num_envs, self.map.num_drives), math.inf, device=dev, dtype=dt)
        # Per env and drive: a demand whose shaped law rings at this step on that inertia (:meth:`submit`).
        self.step_warnings = torch.zeros_like(self.gain_warnings)
        # External torque on each joint [E, J] (a test's disturbance), on top of the drives' and outside their
        # feedback. Written in place.
        self.external_torque = torch.zeros(num_envs, len(physical_joints), device=dev, dtype=dt)
        self.passive_effort = torch.zeros_like(self.external_torque)
        # Static minus dynamic Coulomb friction [E, J] (Nm), returned to a sliding joint. Written in place.
        relief = [desc.joints[n].friction - desc.joints[n].dynamic_friction if n in desc.joints else 0.0
                  for n in physical_joints]
        self.friction_relief = torch.tensor(relief, device=dev, dtype=dt).expand(num_envs, -1).clone()
        # Back-drive friction: the joints of the 1:1 drives whose family records a backdrive_torque.
        backdrive = [(k, physical_joints.index(d.joints[0]), float(desc.family_value(d.family, "backdrive_torque")))
                     for k, d in enumerate(drives)
                     if d.crank is None and desc.family_value(d.family, "backdrive_torque") is not None]
        self.backdrive_drives = torch.tensor([k for k, _, _ in backdrive], device=dev, dtype=torch.long)
        self.backdrive_joints = torch.tensor([j for _, j, _ in backdrive], device=dev, dtype=torch.long)
        self.backdrive_friction = torch.tensor([f for _, _, f in backdrive], device=dev, dtype=dt)
        # Coulomb friction of each joint while its drive is on [E, J] (Nm): the description's, or what a
        # randomization or fit wrote to the solver. Written in place, followed by ``friction_changed = True``.
        self.enabled_friction = torch.tensor([desc.joints[n].friction if n in desc.joints else 0.0
                                              for n in physical_joints], device=dev, dtype=dt).expand(
            num_envs, -1).clone()
        # Whether each back-drive joint's drive is off [E, len(backdrive_drives)], from the latest demand submitted
        # or reset; every drive starts off, as the bank does.
        self.drive_off = torch.ones(num_envs, len(backdrive), device=dev, dtype=torch.bool)
        # Host-side flag for the front end: the solver friction (:meth:`joint_friction`) is due to be written.
        # Set by reset and submit (not by a submit replayed from a CUDA graph: its caller sets it).
        self.friction_changed = True

    # -- demands ----------------------------------------------------------------------------------

    def reset(self, env_ids: torch.Tensor, demand: DriveDemand | None = None) -> None:
        """Reset ``env_ids``: drives off, or ``demand`` (one row per env, or one for all) in force. With solver gains
        ``"demand"`` a reset demand also sets these envs' solver gains (:meth:`refresh_solver_gains`); a reset without
        one leaves them."""
        self.bank.reset(env_ids, demand)
        if self.cfg.solver_gains == "demand" and demand is not None:
            n = len(env_ids)
            kp = demand.stiffness_nm_per_rad.to(self._follow_kp.dtype).expand(n, -1)
            kd = demand.damping_nm_s_per_rad.to(self._follow_kd.dtype).expand(n, -1)
            self._follows[env_ids] = ((demand.law != LAW_DISABLED) & (kp > 0) & (kd > 0)).expand(n, -1)
            self._follow_kp[env_ids] = kp
            self._follow_kd[env_ids] = kd
            self.refresh_solver_gains(env_ids)
        self.gain_warnings.index_fill_(0, env_ids, False)
        self.step_warnings.index_fill_(0, env_ids, False)
        self.external_torque.index_fill_(0, env_ids, 0.0)
        self.passive_effort.index_fill_(0, env_ids, 0.0)
        off = (True if demand is None else
               (demand.law[:, self.backdrive_drives] == LAW_DISABLED).expand(len(env_ids), -1))
        self.drive_off[env_ids] = off
        self.friction_changed = True

    def refresh_solver_gains(self, env_ids: torch.Tensor) -> None:
        """Solver gains ``"demand"``: set ``k0, d0`` of ``env_ids`` (in place) from their reset demand's gains times the
        drives' current ``p_scale``/``d_scale``, the baseline for a drive the solver does not follow, and flag them for
        the front end to write. A front end that redraws the scales after the reset demand calls this again. Nothing
        with ``"baseline"``."""
        if self.cfg.solver_gains != "demand":
            return
        bank, n = self.bank, len(env_ids)
        follows = self._follows[env_ids]
        kp = torch.where(follows, self._follow_kp[env_ids] * bank.p_scale[env_ids].to(self._follow_kp.dtype),
                         self.drive_stiffness.expand(n, -1))
        kd = torch.where(follows, self._follow_kd[env_ids] * bank.d_scale[env_ids].to(self._follow_kd.dtype),
                         self.drive_damping.expand(n, -1))
        self.solver_stiffness[env_ids] = kp
        self.solver_damping[env_ids] = kd
        k0, d0 = self.solver_map.joint_space_gains(kp, kd, self._solver_standing)
        self.k0[env_ids] = k0
        self.d0[env_ids] = d0
        self.solver_gains_changed = True

    def set_drive_inertia(self, solver_armature: torch.Tensor) -> None:
        """Each drive's own-side inertia from the solver joints' armature ``[E, J]`` or ``[J]`` (solver joint order):
        the armature of the drive's 1:1 joint (a native crank shaft, or a 1:1 joint without the link behind it: the
        least inertia it moves). Drives without a 1:1 solver joint (hinge-map ankles) stay unchecked."""
        sm = self.solver_map
        a = solver_armature.to(self.drive_inertia.dtype).expand(self.num_envs, -1)
        self.drive_inertia[:, sm._lin_d] = a[:, sm._lin_j]

    def step_report(self, stiffness: torch.Tensor, damping: torch.Tensor) -> dict:
        """Host-side check of drive gains ``[D]`` or ``[E, D]`` (as demanded, before the scales) against the shaped
        step's bound on each env's drive inertia: per drive, the worst env's damping over its bound (at or above 1
        rings) and whether any env rings. A report for a run's start, not for steady state (it syncs)."""
        bank = self.bank
        kp = stiffness.to(bank.p_scale.dtype) * bank.p_scale
        kd = damping.to(bank.d_scale.dtype) * bank.d_scale
        bound = shaped_damping_bound(kp, self.solver_stiffness, self.solver_damping, self.drive_inertia,
                                     self.cfg.physics_period_ns * 1e-9, lead=self.cfg.target_lead)
        ratio = (kd / bound).amax(0)
        return {d: {"damping_over_bound": float(r), "rings": bool(r >= 1.0)}
                for d, r in zip(self.map.drive_names, ratio.tolist(), strict=True)}

    def joint_friction(self) -> torch.Tensor:
        """Solver Coulomb friction ``[E, J]``: the enabled friction, the back-drive torque on the joints of the 1:1
        drives that are off. The front end writes it when :attr:`friction_changed` (and clears that)."""
        f = self.enabled_friction.clone()
        j = self.backdrive_joints
        f[:, j] = torch.where(self.drive_off, self.backdrive_friction.to(f.dtype), f[:, j])
        return f

    def submit(self, demand: DriveDemand, arrival_ns: torch.Tensor, env_mask: torch.Tensor | None = None):
        # Shaping is stable up to twice the solver gains (the baseline, or each env's reset demand's). The check
        # uses the realized gains (randomized scales included) of the envs this demand reaches.
        bank = self.bank
        flagged = outside_stable_region(
            demand.stiffness_nm_per_rad * bank.p_scale, demand.damping_nm_s_per_rad * bank.d_scale,
            self.solver_stiffness, self.solver_damping) & (demand.law != LAW_DISABLED)
        # The 2x region ignores inertia and step: also flag a drive whose shaft rings at this step under the shaped
        # law (devices.shaping.unstable_shaped_step), which the solver gains "demand" rule out.
        ringing = unstable_shaped_step(
            demand.stiffness_nm_per_rad * bank.p_scale, demand.damping_nm_s_per_rad * bank.d_scale,
            self.solver_stiffness, self.solver_damping, self.drive_inertia, self.cfg.physics_period_ns * 1e-9,
            lead=self.cfg.target_lead) & (demand.law != LAW_DISABLED)
        if env_mask is not None:
            flagged &= env_mask.unsqueeze(1)
            ringing &= env_mask.unsqueeze(1)
        self.gain_warnings |= flagged
        self.step_warnings |= ringing
        self.bank.submit(demand, arrival_ns, env_mask)
        # The friction follows the demand when it is submitted, not when it arrives.
        off = (demand.law[:, self.backdrive_drives] == LAW_DISABLED).expand_as(self.drive_off)
        if env_mask is not None:
            off = torch.where(env_mask.unsqueeze(1), off, self.drive_off)
        self.drive_off.copy_(off)
        self.friction_changed = True

    # -- stepping ---------------------------------------------------------------------------------

    def pre_physics(self, t0_ns: int | torch.Tensor, q: torch.Tensor, qd: torch.Tensor,
                    state: tuple | None = None) -> torch.Tensor:
        """Joint position targets ``[E, J]`` for the step starting at ``t0_ns`` (velocity target 0). ``state``: the
        drive-frame state of ``q, qd`` if already computed (``DriveJointMap.drive_state``)."""
        qdrv, vdrv, self._jacs = state if state is not None else self.solver_map.drive_state(q, qd)
        out = self._keep("last", self.bank.compute(t0_ns, t0_ns + self.cfg.physics_period_ns, qdrv, vdrv))
        tau = self.solver_map.joint_torque(out.applied, self._jacs) + self.external_torque + self._relief(qd, out)
        self.passive_effort.copy_(tau)
        self.passive_effort.index_fill_(1, self.actuated, 0.0)
        target = q.clone()
        a = self.actuated
        target[:, a] = shaped_position_target(q[:, a], qd[:, a], tau[:, a], self.k0[:, a], self.d0[:, a])
        if self.cfg.target_lead:
            target[:, a] += qd[:, a] * (self.cfg.physics_period_ns * 1e-9)
        return target

    def _relief(self, qd: torch.Tensor, out: DriveOutput) -> torch.Tensor:
        """Sliding-friction relief ``[E, J]`` at joint velocity ``qd``; none on joints whose 1:1 drive is off."""
        on = torch.ones_like(qd)
        on[:, self.solver_map._lin_j] = out.enabled_fraction[:, self.solver_map._lin_d].to(qd.dtype)
        return self.friction_relief * torch.tanh(qd / SLIDING_VELOCITY_RAD_S) * on

    def feedback(self, q: torch.Tensor, qd: torch.Tensor, link: torch.Tensor | None = None) -> DriveFeedback:
        """Drive-frame feedback after the step (state ``q, q̇``; torques of the step just taken). The drive-frame
        state is kept as :attr:`post_state` for the next :meth:`pre_physics`. ``link`` ``[E, D]``: the angle each
        drive's link is past its own side (a give or crank spring), drive frame; the position, which the bank regulates
        and the feedback reports, is then the link's and the velocity stays the drive side's, as on the robot (the
        P term on the joint encoder, the D term on the motor's). None: the drive side's."""
        qdrv, vdrv, jacs = self.solver_map.drive_state(q, qd)
        if link is not None:
            qdrv = qdrv + link
        self._keep("post_state", (qdrv, vdrv, tuple(jacs)))
        qdrv, vdrv, _ = self.post_state
        z = torch.zeros_like(qdrv)
        last = self.last
        return DriveFeedback(qdrv, vdrv, last.applied if last else z, last.demanded if last else z)

    def _keep(self, name: str, value):
        """Store a step output in buffers that persist across steps (copied in place after the first), so a
        captured CUDA graph that reads it sees every later step's value."""
        kept = getattr(self, name)
        if kept is None:
            leaves = [t.clone() for t in _leaves(value)]
            kept = _rebuild(value, iter(leaves))
            setattr(self, name, kept)
        else:
            for dst, src in zip(_leaves(kept), _leaves(value), strict=True):
                dst.copy_(src)
        return kept


def _leaves(value) -> list[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (tuple, list)):
        return [t for v in value for t in _leaves(v)]
    return [t for f in fields(value) for t in _leaves(getattr(value, f.name))]


def _rebuild(template, leaves):
    if isinstance(template, torch.Tensor):
        return next(leaves)
    if isinstance(template, (tuple, list)):
        return type(template)(_rebuild(v, leaves) for v in template)
    return type(template)(**{f.name: _rebuild(getattr(template, f.name), leaves) for f in fields(template)})
