"""Ankle linkage compliance: a torsional spring and damper between each crank drive's output and its crank arm.

An asset built with ``ankle_compliance`` (:func:`humanoid_sim.model.usd.build_asset`) splits each native crank shaft
in two: the drive's joint turns a light output body (the drive's output flange), and a coaxial revolute joint, the
spring, joins that output to the crank arm. The spring's joint PD, target zero, is the compliance: stiffness
``k`` (N m/rad) and damping ``c`` (N m s/rad) per crank, written to the solver like any joint gain. The drive's
encoder reads the output, so the drive feedback (and :meth:`~humanoid_sim.train.plant.RobotPlant.measured`) stays
the crank reading a rigid linkage would give, while the foot (the ankle hinges, ``truth()``) deflects under load.

Statics, used by the self-checks and by fits. With ``J = dθ/dq`` the crank-per-hinge Jacobian
(:meth:`~humanoid_sim.transmissions.ankle.AnkleTransmission.jacobian`, drive frame) and ``K = diag(k)``:

* a static torque ``τ`` on the hinges (pitch, roll) moves the foot by ``δq = C τ`` from the pose the cranks' readings
  imply, with the foot compliance ``C = J⁻¹ K⁻¹ J⁻ᵀ``;
* the cranks hold that load with drive torques ``τ_d = -J⁻ᵀ τ``, so the deflection also follows from the drives'
  own torques: ``δq = -J⁻¹ K⁻¹ τ_d``. A crank's spring angle is ``-τ_d / k`` (drive frame).

The equivalent foot stiffness is ``Jᵀ K J``. On a symmetric two-crank ankle (the V1's, ``J ≈ [[-a, -b], [a, -b]]``
with ``a ≈ b ≈ 1``) its pitch and roll diagonal both follow the sum of the two crank stiffnesses, in a ratio the
geometry fixes; their difference sets only the pitch-roll coupling. A spring along each rod instead (axial stiffness ``k_a``) gives the same
statics with ``k = k_a r²``, ``r`` the crank's moment arm about the shaft across the rod; the two differ only in how
``r`` changes with the crank angle.

Nothing here is a robot value: the stiffness and damping are knobs (the profile's ``physics.ankle_compliance``, the
plant's ``ankle_spring_stiffness`` and ``ankle_spring_damping``), fitted in humanoid-learning.

Joint give is the same mechanism for any 1:1 drive joint (the V1's hips and knee first). An asset built with
``joint_give`` (:func:`humanoid_sim.model.usd.build_asset`) splits each named joint in two: the joint itself, still
named as the description names it and still the drive's, turns a light output body, and a coaxial revolute joint
``<joint>_give`` joins that output to the link. Its joint PD, target zero, is the give: stiffness ``k`` (N m/rad) and
damping ``c`` (N m s/rad) per joint, from the profile's ``physics.joint_give`` or the description (a joint's
``give_stiffness_nm_per_rad`` and ``give_damping_nm_s_per_rad``, else its family's), randomizable per env
(``joint_give_stiffness``, ``joint_give_damping``). The drive's encoder reads the output, so the measured joint position
(drive feedback, :meth:`~humanoid_sim.train.plant.RobotPlant.measured`, ``Truth.joint_pos``) stays the drive side's,
while the link sits ``θ`` further, ``Truth.joint_give_rad``, in the joint's own coordinates. Statics: a torque ``τ`` on
the link about the joint's axis, held by the drive, deflects the link by ``τ / k`` (:func:`give_deflection`).

Lash. A give or a crank spring may carry play: between the drive's side and the link the gears have a gap of half
width ``b`` (rad, the joint's own coordinates), and the spring acts only beyond it. With ``θ`` the link's angle past
the drive's reading, the spring's torque on the link is ``-k (θ - clip(θ, -b, b)) - c θ̇``: none inside the gap,
the spring beyond it, symmetric. The solver's joint PD carries ``-k (θ - t) - c θ̇`` for a constant target ``t``, so
the plant moves the target each physics step to ``t = clip(θ + θ̇ Δt, -b, b)``: the clip of the angle the link is
about to reach (:func:`lash_target`). Beyond the gap this is exactly the spring about the gap's edge; inside it the
joint is free but for ``k Δt²`` of added inertia about its axis (the extrapolation of a target that follows the
joint makes the PD resist only a change of velocity), and a target from the angle alone (no extrapolation) would
add a drag of ``k Δt`` instead (:func:`lash_drag`). Statics: a load ``τ`` held by the drive deflects the link by
``τ / k + b sign(τ)``, and none when it is zero (:func:`give_deflection`). Damping acts across the gap too (a viscous
term of the gears), which the fits do not separate from the spring's.

Pitch lash and the ankle's modes. The play of an ankle is in the foot's pitch alone: the roll behaves as a plain spring.
A lash on each crank spring (above) cannot do that, since the two cranks turn together for a roll and against each other for a
pitch, so each crank's gap would open for both. Two equal springs also tie the foot's pitch and roll stiffness together by the
linkage's geometry (``(Jᵀ K J)`` diagonal, pitch over roll about 0.83). The plant therefore sets the springs' targets from the
foot's own pitch and roll. With ``s`` the two springs' angles in the drive frame (:func:`link_offset`), the foot's pitch and
roll they allow are ``δ = J⁻¹ s`` (:func:`mode_deflection`), and the targets go to ``J (δ - β (δ - edge))``
(:func:`ankle_mode_target`): ``edge`` is the pitch clipped to a gap of half width ``P`` and the roll at zero, and ``β`` the
share of the springs' stiffness left in each mode, so the foot's stiffness is ``β_pitch (Jᵀ K J)[pitch, pitch]`` beyond the
gap in pitch and ``β_roll (Jᵀ K J)[roll, roll]`` in roll. The springs are made stiff enough for the stiffer of the two, so a
softer mode has a share below 1; each share is the mode's wanted stiffness over what the springs give, capped at 1. ``J`` is
the Jacobian at the standing pose, fixed; the springs of an ankle must share their stiffness. The part of a mode the target
follows adds ``k Δt²`` of inertia about it, as in a lash. With the cranks not closing on the link
(``physics.link_feedback`` off for ``ankle_compliance``) the drive's reading, and so the policy's, is the springs' drive side:
it does not see the play or the compliance, the foot does, as with the V1's rods, ball joints and foot, which sit behind the
crank encoders.

Closing the drive on the link. The robot's drive measures the link (its joint encoder) for the P term and the motor
for the D term. With ``physics.link_feedback`` the plant does the same: the drive's position, as the bank regulates
on it and as the policy reads it, is the link's (the drive side plus the give or crank spring angle, drive frame,
:func:`link_offset`), and its velocity stays the drive side's. Off, the drive regulates and reports the drive side,
and the link sags behind it unobserved. The knob may be set for the give and for the crank springs apart
(``{joint_give: bool, ankle_compliance: bool}``).

Load tilt is the same construction for a tilt that no torque on the joint sets but the leg's vertical load does. An asset
built with ``load_tilt`` (:func:`humanoid_sim.model.usd.build_asset`) adds, behind each named joint on a leg's chain
(:func:`tilt_legs`), a body and a coaxial revolute joint ``<joint>_tilt`` between that body and the link. The joint is
a stiff joint PD whose target the plant sets every physics step from the vertical contact force on the leg's sole,
``θ = θ_max min(1, F / F_sat)`` (:func:`load_tilt`): the link, and everything it carries (for the knee, the shank and the
ankle), sits ``θ`` past the pose the encoders imply, and ``F`` the sole's vertical force from the step before. The
encoders read the drive side: the measured joint positions stay the drive's, ``Truth.load_tilt_rad`` is the tilt. ``θ_max``
(``load_tilt_angle``, signed, in the joint's own coordinates, 0 turns it off) and ``F_sat`` (``load_tilt_saturation_load``)
are per env and joint knobs (selector ``tilt_joints``); the PD's stiffness and damping are solver choices
(``physics.load_tilt``), stiff enough that a drive torque through the joint moves the tilt only by ``τ / k``. A joint carries
at most one compliance: a joint named in ``--load-tilt`` has no joint give (the other joints keep theirs), since a give
and a tilt in series cannot be told apart from the encoders and would count the sag twice.
"""

from __future__ import annotations

import re

import torch

SPRING_SUFFIX = "_spring"
GIVE_SUFFIX = "_give"
TILT_SUFFIX = "_tilt"
OUTPUT_SUFFIX = "_output"


def spring_joints(desc) -> dict[str, str]:
    """Each crank drive's spring joint name in an asset built with ankle compliance, in the description's drive
    order: ``{drive: <crank joint>_spring}``."""
    out = {}
    for linkage in desc.linkages:
        joints = desc.ankle_model.payload["sides"][linkage.side]["usd_joints"]
        for role, drive in (("upper", linkage.upper), ("lower", linkage.lower)):
            out[drive] = joints[role] + SPRING_SUFFIX
    return {d: out[d] for d in desc.drives if d in out}


def output_body(crank_joint: str) -> str:
    """The name of the drive output body the asset adds behind ``crank_joint``."""
    return crank_joint + OUTPUT_SUFFIX


def give_joint(joint: str) -> str:
    """The name of the give joint the asset adds behind drive joint ``joint``."""
    return joint + GIVE_SUFFIX


def give_candidates(desc) -> list[str]:
    """The joints that can carry give, in the description's order: those a drive moves one to one."""
    return [n for n in desc.joints if any(d.crank is None and d.joints == (n,) for d in desc.drives.values())]


def resolve_give(desc, patterns) -> tuple[str, ...]:
    """The joint names ``patterns`` select (each a joint name or a regex over them, matched in full), in the
    description's order. Raises for a pattern that selects nothing or a joint that cannot carry give (a joint no
    drive moves one to one: the ankle hinges, whose compliance is the cranks')."""
    if isinstance(patterns, str):
        patterns = [patterns]
    candidates = give_candidates(desc)
    chosen = set()
    for pattern in patterns:
        found = [n for n in candidates if re.fullmatch(pattern, n)]
        if not found:
            raise ValueError(f"joint give: {pattern!r} selects no joint of {candidates}")
        chosen.update(found)
    return tuple(n for n in candidates if n in chosen)


def tilt_joint(joint: str) -> str:
    """The name of the load-tilt joint the asset adds behind drive joint ``joint``."""
    return joint + TILT_SUFFIX


def tilt_output_body(joint: str) -> str:
    """The name of the body between the drive side and the load-tilt joint of ``joint``."""
    return joint + TILT_SUFFIX + OUTPUT_SUFFIX


def _leg_chains(desc, profile: dict) -> dict[str, list[str]]:
    """``{sole body: the description's joints from the base down to it}`` for each sole the profile names
    (``model.sole.joints``: the joint whose child is the foot), walking the native USD's joint tree."""
    source = desc.usd_model
    if source is None:
        raise ValueError("load tilt needs the native USD (a profile with model.usd)")
    parent = {}
    for name in desc.joints:
        up, child = source.joint_bodies(name)
        parent[child] = (up, name)
    chains = {}
    for joint in profile["model"]["sole"]["joints"].values():
        body = source.joint_bodies(joint)[1]
        chain, at = [], body
        while at in parent:
            at, name = parent[at][0], parent[at][1]
            chain.append(name)
        chains[body] = chain[::-1]
    return chains


def tilt_legs(desc, profile: dict) -> dict[str, str]:
    """``{joint: sole body}`` of every joint that can carry load tilt, in the description's order: the 1:1 drive joints
    on the chain from the base to one sole only (the V1's hips and knee), each with the sole whose vertical load drives it."""
    chains = _leg_chains(desc, profile)
    out = {}
    for name in give_candidates(desc):
        soles = [sole for sole, chain in chains.items() if name in chain]
        if len(soles) == 1:  # a joint above both legs (the waist) carries no one leg's load
            out[name] = soles[0]
    return out


def resolve_tilt(desc, profile: dict, patterns) -> tuple[str, ...]:
    """The joint names ``patterns`` select (each a joint name or a regex over them, matched in full) among those that
    can carry load tilt (:func:`tilt_legs`), in the description's order. Raises for a pattern that selects nothing."""
    if isinstance(patterns, str):
        patterns = [patterns]
    candidates = list(tilt_legs(desc, profile))
    chosen = set()
    for pattern in patterns:
        found = [n for n in candidates if re.fullmatch(pattern, n)]
        if not found:
            raise ValueError(f"load tilt: {pattern!r} selects no joint of {candidates}")
        chosen.update(found)
    return tuple(n for n in candidates if n in chosen)


def load_tilt(load: torch.Tensor, angle: torch.Tensor, saturation_load: torch.Tensor) -> torch.Tensor:
    """The tilt (rad, in the joint's own coordinates) under a vertical load of ``load`` (N): ``angle`` at and above
    ``saturation_load``, ``angle * load / saturation_load`` below it, zero without load (a foot never pulls). The
    broadcasting arguments are per env and joint."""
    return angle * (load / saturation_load).clamp(0.0, 1.0)


def give_deflection(load: torch.Tensor, stiffness: torch.Tensor, play: torch.Tensor | float = 0.0) -> torch.Tensor:
    """Static link deflection ``τ / k + b sign(τ)`` (rad) under torque ``τ`` (N m) on the link about the joint's axis,
    held by the drive, for a give of stiffness ``k`` (N m/rad) and half play ``b`` (rad, none by default): the gap
    is taken up first, then the spring."""
    return load / stiffness + play * torch.sign(load)


def lash_target(theta: torch.Tensor, theta_dot: torch.Tensor, play: torch.Tensor, dt_s: float) -> torch.Tensor:
    """The give joint's PD target (rad) for the next step: ``clip(θ + θ̇ Δt, -b, b)``, with ``θ`` the link's angle past
    the drive's reading, ``θ̇`` its rate, ``b`` the half play and ``Δt`` the physics step. The joint's PD then holds
    ``-k (θ - t)``: the spring of :func:`lash_torque` to within the extrapolation."""
    return torch.maximum(torch.minimum(theta + theta_dot * dt_s, play), -play)


def mode_deflection(rows: torch.Tensor, spring: torch.Tensor) -> torch.Tensor:
    """The foot's pitch and roll ``δq = J⁻¹ s`` (rad) the springs' angles allow: ``rows`` is ``J⁻¹`` ``[..., 2, 2]`` (pitch
    row, roll row) and ``spring`` the two springs' angles ``s`` ``[..., 2]`` in the drive frame."""
    return (rows * spring.unsqueeze(-2)).sum(-1)


def ankle_mode_target(rows: torch.Tensor, columns: torch.Tensor, spring: torch.Tensor, spring_rate: torch.Tensor,
                      play: torch.Tensor, share: torch.Tensor, dt_s: float) -> torch.Tensor:
    """The two springs' PD targets (rad, drive frame ``[..., 2]``) for the next step of an ankle with a gap of half width
    ``P`` in the foot's pitch and the springs' stiffness shared out over the two modes: with ``δ = δq + δq̇ Δt`` the pitch
    and roll the springs are about to allow, the rest point is ``J (δ - share (δ - edge))``, ``edge = (clip(δ_pitch, -P, P),
    0)``. A share of 1 in a mode leaves the springs' whole stiffness in it, a share ``β`` makes the foot's stiffness in that
    mode ``β (Jᵀ K J)`` there, 0 none. ``columns`` is ``J`` ``[..., 2 (crank), 2 (pitch, roll)]``, ``share`` ``[..., 2]``
    (pitch, roll), ``play`` ``[...]``."""
    ahead = mode_deflection(rows, spring + spring_rate * dt_s)
    edge = torch.stack([torch.maximum(torch.minimum(ahead[..., 0], play), -play), torch.zeros_like(ahead[..., 1])], -1)
    return (columns * (ahead - share * (ahead - edge)).unsqueeze(-2)).sum(-1)


def lash_torque(theta: torch.Tensor, theta_dot: torch.Tensor, stiffness: torch.Tensor, damping: torch.Tensor,
                play: torch.Tensor) -> torch.Tensor:
    """Torque (N m) on the link from the give: ``-k (θ - clip(θ, -b, b)) - c θ̇``. Zero inside the gap, ``-k`` times
    the overshoot beyond it, odd in ``θ``."""
    return -stiffness * (theta - torch.maximum(torch.minimum(theta, play), -play)) - damping * theta_dot


def lash_drag(stiffness: torch.Tensor, dt_s: float) -> torch.Tensor:
    """The viscous drag (N m s/rad) a target held at the previous angle, with no extrapolation, adds inside the gap:
    ``-k (θ_{n+1} - θ_n) = -k Δt θ̇``. It is why :func:`lash_target` extrapolates."""
    return stiffness * dt_s


def lash_inertia(stiffness: torch.Tensor, dt_s: float) -> torch.Tensor:
    """The inertia (kg m²) :func:`lash_target`'s extrapolated target adds about the give's axis inside the gap:
    ``k Δt²``."""
    return stiffness * dt_s * dt_s


def link_offset(sign: torch.Tensor, give: torch.Tensor) -> torch.Tensor:
    """The link's angle past the drive's reading in the drive frame, ``sign · θ``, from the give joint's angle ``θ``
    (the joint's own coordinates) and the drive's sign: what the drive's position reading gains when it closes on the
    link instead of its own side."""
    return sign * give


def foot_compliance(jacobian: torch.Tensor, stiffness: torch.Tensor) -> torch.Tensor:
    """``C = J⁻¹ K⁻¹ J⁻ᵀ`` ``[..., 2, 2]`` (rad per N m on the hinges) from ``J`` ``[..., 2, 2]`` and the cranks'
    stiffness ``[..., 2]`` (N m/rad)."""
    inv = torch.linalg.inv(jacobian)
    return inv @ torch.diag_embed(1.0 / stiffness) @ inv.transpose(-1, -2)


def foot_stiffness(jacobian: torch.Tensor, stiffness: torch.Tensor) -> torch.Tensor:
    """``Jᵀ K J`` ``[..., 2, 2]`` (N m/rad on the hinges)."""
    return jacobian.transpose(-1, -2) @ torch.diag_embed(stiffness) @ jacobian


def deflection_under_load(jacobian: torch.Tensor, stiffness: torch.Tensor, hinge_torque: torch.Tensor) -> torch.Tensor:
    """Static foot deflection ``[..., 2]`` (pitch, roll) under hinge torque ``τ`` ``[..., 2]``: ``C τ``."""
    return (foot_compliance(jacobian, stiffness) @ hinge_torque.unsqueeze(-1)).squeeze(-1)


def deflection_from_drive_torque(jacobian: torch.Tensor, stiffness: torch.Tensor,
                                 drive_torque: torch.Tensor) -> torch.Tensor:
    """Static foot deflection ``[..., 2]`` from the cranks' drive torques ``[..., 2]`` (drive frame):
    ``-J⁻¹ K⁻¹ τ_d``."""
    spring = -drive_torque / stiffness
    return torch.linalg.solve(jacobian, spring.unsqueeze(-1)).squeeze(-1)


def equal_crank_stiffness(jacobian: torch.Tensor, pitch_nm_per_rad: torch.Tensor | float) -> torch.Tensor:
    """The equal stiffness ``[..., 2]`` of both cranks that gives the foot the pitch stiffness ``pitch_nm_per_rad``
    (the ``[0, 0]`` entry of ``Jᵀ K J``) at the pose of ``J``."""
    k = torch.as_tensor(pitch_nm_per_rad, dtype=jacobian.dtype, device=jacobian.device) / jacobian[..., :, 0].square().sum(-1)
    return k.unsqueeze(-1).expand(*k.shape, 2)
