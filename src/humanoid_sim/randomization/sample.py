"""Draw :class:`~humanoid_sim.randomization.spec.ParamSpec` lists into per-env tensors, batched on the device.

Every parameter starts at its nominal ``[E, N]`` (``[E, N, W]`` for vector parameters). Startup specs apply
first, in order, giving the startup value; reset specs then apply on top of it, in order, for the envs being
reset. Draws use the plant's own generator, so a seed reproduces them.
"""

from __future__ import annotations

import math
import re
import zlib

import torch

from humanoid_sim.randomization.spec import AXES, PARAMS, ParamSpec


class Randomizer:
    def __init__(self, specs: list[ParamSpec], nominal: dict[str, torch.Tensor], names: dict[str, list[str]], *,
                 num_envs: int, device="cpu", seed: int = 0, level: float = 1.0):
        """``nominal``: every parameter the specs use, ``[E, N(, W)]``. ``names``: target names for ``body``,
        ``joint`` and ``drive`` (``env`` and ``axis`` are implicit)."""
        self.specs = list(specs)
        self.num_envs, self.device = num_envs, torch.device(device)
        self.nominal = {k: v.clone() for k, v in nominal.items()}
        self.names = {**names, "env": ["env"], "axis": list(AXES)}
        self._cols: list[torch.Tensor] = []
        for spec in self.specs:
            p = PARAMS[spec.param]
            if spec.param not in self.nominal:
                raise ValueError(f"no nominal value for {spec.param}")
            pool = self.names[p.target]
            cols = [i for i, n in enumerate(pool) if re.fullmatch(spec.select, n)]
            if not cols:
                raise ValueError(f"{spec.param}: {spec.select!r} selects no {p.target} of {pool}")
            want = (self.num_envs, len(pool)) + ((p.width,) if p.width > 1 else ())
            if tuple(self.nominal[spec.param].shape) != want:
                raise ValueError(f"{spec.param}: nominal shape {tuple(self.nominal[spec.param].shape)} != {want}")
            self._cols.append(torch.tensor(cols, device=self.device))
        self.cohorts = self._draw_cohorts(seed)
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.level = float(level)
        self.startup_values: dict[str, torch.Tensor] = {}
        self.values: dict[str, torch.Tensor] = {}
        self.draw_startup()

    def _draw_cohorts(self, seed: int) -> dict[str, torch.Tensor]:
        """Each cohort's envs, ``[E]`` bool by name: ``round(share * E)`` of them. Drawn on the CPU with a generator of its own,
        so the membership does not depend on the device and the other draws do not depend on the cohorts."""
        shares: dict[str, float] = {}
        for spec in self.specs:
            if spec.cohort is not None and shares.setdefault(spec.cohort, spec.cohort_share) != spec.cohort_share:
                raise ValueError(f"cohort {spec.cohort!r} has two shares: {shares[spec.cohort]} and {spec.cohort_share}")
        out = {}
        for name, share in shares.items():
            generator = torch.Generator().manual_seed((int(seed) << 32) ^ zlib.crc32(name.encode()))
            member = torch.zeros(self.num_envs, dtype=torch.bool)
            member[torch.randperm(self.num_envs, generator=generator)[:round(share * self.num_envs)]] = True
            out[name] = member.to(self.device)
        return out

    @property
    def physics_params(self) -> list[str]:
        return sorted({s.param for s in self.specs if s.kind == "physics"})

    def draw_startup(self) -> None:
        """Startup draws for every env (and the reset draws on top). Called at construction and per level."""
        self.startup_values = {k: v.clone() for k, v in self.nominal.items()}
        everyone = torch.arange(self.num_envs, device=self.device)
        for spec, cols in zip(self.specs, self._cols, strict=True):
            if spec.startup:
                self._apply(spec, cols, self.startup_values, everyone)
        self.values = {k: v.clone() for k, v in self.startup_values.items()}
        self.draw_reset(everyone)

    def draw_reset(self, env_ids: torch.Tensor) -> None:
        """Redraw the reset-scope parameters of ``env_ids`` (device parameters only)."""
        touched = {s.param for s in self.specs if not s.startup}
        for k in touched:
            self.values[k][env_ids] = self.startup_values[k][env_ids]
        for spec, cols in zip(self.specs, self._cols, strict=True):
            if not spec.startup:
                self._apply(spec, cols, self.values, env_ids)

    def set_level(self, level: float) -> None:
        self.level = float(level)
        self.draw_startup()

    def _apply(self, spec: ParamSpec, cols: torch.Tensor, values: dict[str, torch.Tensor], env_ids: torch.Tensor):
        value = values[spec.param]
        width = value.shape[2:] if value.dim() == 3 else ()
        shape = (len(env_ids), len(cols) if spec.per_target else 1) + tuple(width)
        if spec.buckets is None:
            x = self._sample(spec, shape, cols)
        else:
            indices = torch.randint(spec.buckets, shape, generator=self.generator, device=self.device)
            if spec.axis_ranges is None:
                x = self._sample(spec, (spec.buckets,), cols)[indices]
            else:
                table = self._sample(spec, (spec.buckets, shape[-1]), cols)
                x = table[indices, torch.arange(shape[-1], device=self.device)]
        x = x.expand(len(env_ids), len(cols), *width)
        current = value[env_ids][:, cols]
        if spec.op == "scale":
            new = current * x
        elif spec.op == "add":
            new = current + x
        else:
            new = x.to(current.dtype).clone()
        if spec.cohort is not None:
            member = self.cohorts[spec.cohort][env_ids]
            new = torch.where(member.reshape(-1, *(1,) * (new.dim() - 1)), new, current.to(new.dtype))
        rows = env_ids.unsqueeze(1)
        value[rows, cols.unsqueeze(0)] = new.to(value.dtype)

    def _sample(self, spec: ParamSpec, shape: tuple[int, ...], cols: torch.Tensor) -> torch.Tensor:
        axes = spec.axis_ranges
        if axes is None:
            lo, hi = spec.range
        else:  # [W] bounds broadcast over the trailing dimension, the selected axes for the IMU's
            lo, hi = (torch.tensor(b, dtype=torch.float64, device=self.device) for b in zip(*axes, strict=True))
            if PARAMS[spec.param].target == "axis":
                lo, hi = lo[cols], hi[cols]
        u = torch.rand(shape, generator=self.generator, device=self.device, dtype=torch.float64)
        if spec.dist == "discrete_uniform":
            count = round((hi - lo) / spec.quantum) + 1 if axes is None else torch.round((hi - lo) / spec.quantum) + 1
            x = lo + torch.floor(u * count) * spec.quantum
            centre = 0.5 * (lo + hi)
        elif spec.dist == "uniform":
            x = lo + (hi - lo) * u
            centre = 0.5 * (lo + hi)
        elif spec.dist == "log_uniform":
            if axes is None:
                x = torch.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * u)
                centre = math.sqrt(lo * hi)
            else:
                x = torch.exp(torch.log(lo) + (torch.log(hi) - torch.log(lo)) * u)
                centre = torch.sqrt(lo * hi)
        else:
            x = lo + hi * torch.randn(shape, generator=self.generator, device=self.device, dtype=torch.float64)
            centre = lo
        if spec.levels:
            identity = {"scale": 1.0, "add": 0.0, "set": centre}[spec.op]
            x = identity + self.level * (x - identity)
        return x
