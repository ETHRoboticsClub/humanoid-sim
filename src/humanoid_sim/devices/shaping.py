"""Target shaping: realize a modeled force with constant solver PD gains.

The solver integrates its PD over the step: MJWarp's ``rk4`` (the profiles' integrator) explicitly, damping
included; ``implicitfast`` would treat the damping implicitly; Kamino's implicit PD is modeled as the same. Changing
solver gains at run time costs a model update, so the gains stay at constant per-episode values ``k0, d0`` and every
other force law (the drive's own gains, the torque-speed envelope and torque cap, arrival blending) is realized by
moving the position target:

    k0 (target − q) + d0 (0 − q̇) = force   ⇒   target = q + (force + d0 q̇) / k0

With the drive's own gains equal to ``k0, d0`` this is exactly the solver's PD on the demanded target.
Otherwise the solver applies ``force − k0 Δq − d0 Δq̇`` over the step, stable while ``K ≤ 2 k0`` and
``D ≤ 2 d0`` (walk v2, rc_humanoid_rl_lab ``walk_v2/core.py:177-210``).

That 2x region ignores the joint's inertia and the step. On an implicit solver PD row (Kamino's: the P term at the
step's end, ``k0 (target − q − dt q̇⁺) − d0 q̇⁺``) one shaft of inertia ``I`` under the shaped law steps as

    (I/dt + k0 dt + d0) q̇⁺ = (I/dt + d0 − D [+ k0 dt with the target lead]) q̇ − K (q − q*)

and the Jury conditions of that two-state map leave one that can fail:

    D < 2 I/dt + 2 d0 + (k0 (1 + lead) − K/2) dt        (:func:`shaped_damping_bound`)

A light shaft at a D well over ``d0`` breaks it: the velocity flips sign every step, a limit cycle at the Nyquist rate
that the torque limit bounds (the V1's ankle cranks at 160 and 4.2 N m (s)/rad on 22.1 and 1.41, 5 ms, below about
0.0042 kg m² of armature). With the solver PD at the drive's own gains (``k0 = K``, ``d0 = D``: the plant's
``solver_gains="demand"``) the bound holds for every ``I > 0``. The shaft alone is the conservative case: whatever the
joint carries behind it (a link, a spring and a foot) adds inertia and passive damping.
"""

from __future__ import annotations

import torch


def shaped_position_target(q: torch.Tensor, qd: torch.Tensor, force: torch.Tensor, k0: torch.Tensor,
                           d0: torch.Tensor) -> torch.Tensor:
    return q + (force + d0 * qd) / k0


def solver_force(target: torch.Tensor, q: torch.Tensor, qd: torch.Tensor, k0: torch.Tensor,
                 d0: torch.Tensor) -> torch.Tensor:
    """Force the solver PD produces at state ``q, q̇`` (velocity target 0)."""
    return k0 * (target - q) - d0 * qd


def outside_stable_region(stiffness: torch.Tensor, damping: torch.Tensor, k0: torch.Tensor,
                          d0: torch.Tensor) -> torch.Tensor:
    """True where demanded gains exceed ``2 k0`` or ``2 d0`` (shaping is no longer guaranteed stable)."""
    return (stiffness > 2 * k0) | (damping > 2 * d0)


def shaped_damping_bound(stiffness: torch.Tensor, k0: torch.Tensor, d0: torch.Tensor, inertia: torch.Tensor,
                         period_s: float, *, lead: bool = False) -> torch.Tensor:
    """The largest drive damping one shaft of ``inertia`` carries under shaping at drive stiffness ``stiffness`` on an
    implicit solver PD at ``k0, d0`` and step ``period_s`` (module docstring; broadcasting). ``lead``: the plant's
    target lead, which moves the solver's P term to the step start."""
    return 2.0 * inertia / period_s + 2.0 * d0 + (k0 * (2.0 if lead else 1.0) - 0.5 * stiffness) * period_s


def unstable_shaped_step(stiffness: torch.Tensor, damping: torch.Tensor, k0: torch.Tensor, d0: torch.Tensor,
                         inertia: torch.Tensor, period_s: float, *, lead: bool = False) -> torch.Tensor:
    """True where a shaft of ``inertia`` at drive gains ``stiffness, damping`` on solver gains ``k0, d0`` rings at the
    step (``damping`` at or over :func:`shaped_damping_bound`). Where the solver gains are the drive's it is False."""
    return damping >= shaped_damping_bound(stiffness, k0, d0, inertia, period_s, lead=lead)
