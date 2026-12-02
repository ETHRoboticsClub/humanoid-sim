"""What a drive reports for its physical state: the training plant's mirror of Controls' fake drive.

In the runtime, Controls' ``Epos4Slave`` turns the plant's physical feedback into the drive's process data; in
training this module does the same for the measured drive feedback. Source: ETHRC-Humanoid-Controls
``ros2_ws/src/sim/ethrc_fake_ethercat/src/Epos4Slave.cpp`` @ 3fa2c567a (``setFeedback``, ``reportedPosition``,
``reportedMotorEncoderVelocityMilliRpm``, ``torqueEstimate_mNm``):

* position: whole encoder counts of the drive's reading, ``round(position · cpr / 2π)``, plus a jitter of -1, 0
  or +1 count on every read; the master reads ``counts · 2π / cpr``;
* velocity: the joint velocity the drive computes from its motor encoder, EPOS4 0x34CA ("joint velocity actual
  value"), which Joint Host reads since Controls e81f4ec15 (``ethrc_joint_host/src/ethercat/Bus.cpp``; 0x606C,
  whole output-encoder counts per sample, 3.8 rad/s per count on a 4096-count encoder, is no longer mapped):
  whole motor-encoder increments per controller sample through the gear (modeled, as the fake drive models it; not
  yet checked against robot traces of 0x34CA), ``round(velocity · n / 2π · T)`` with
  ``n = 4 · pulses · gear numerator / gear denominator`` increments per joint revolution and ``T = 1 /
  controller_rate_hz``, back to rad/s and to the object's whole milli-rpm. ``n`` is the profile's
  (``devices.encoders.<family>``: ``motor_encoder_pulses`` and ``gear_reduction``), else the fake drive's HEJ90
  figures, 20480 pulses behind a 4761/169 gear, which Controls' fake bank keeps for every family: 2.31e6
  increments per revolution, 0.0068 rad/s per increment per 400 us sample. It is the drive side's velocity (the
  plant's feedback keeps the drive side's velocity when a give or crank spring moves the link), as 0x34CA is the
  motor's;
* torque: the applied torque in whole mNm (0x3672). The demanded torque passes through.

The velocity carries no noise beyond its quantization. The dither measured on 0x606C (at rest, 31 to 33 % of its
samples a count off zero) is not applied to 0x34CA: 0x34CA's noise has not been measured.

One error the fake drive does not have is added, switchable (zero turns it off) and measured on the robot (PDO
feedback of the V1 excitation captures exc-53f09771 and exc-5fd2bcca, 2026-10-28, in windows where the drive sat
within 2 counts for 100 samples, about 0.5 s; the figures per family are the profile's ``devices.feedback_noise``):

* torque noise: white Gaussian noise of ``torque_noise_nm`` on the applied torque before it is rounded to mNm
  (lag-1 autocorrelation 0.0). Standard deviation of the torque reading at rest, median over the windows: 0.46 Nm on
  the HEJ90 (per drive 0.24 to 0.65; the waist yaw, which carries load that drifts, 1.2), 0.11 Nm on the HEJ70, 0.05
  Nm on the HEJ50. It is measured at rest; in motion the reading varies far more (the drive's current follows its
  loop), which is torque, not noise, and is not modeled.

Position jitter is unchanged: the sim's -1, 0, +1 (uniform) differs from the window's median count in 67 % of the
samples at rest; the robot's differs in 25 to 30 %, about 2.5 times less. Counts and mNm rounding match the robot.

The drive's position reading includes its offset from the truth (the plant's ``encoder_offset``), as the drive
regulates; it is quantized here. Batched ``[E, D]``; the jitter is drawn per read from the module's generator.
"""

from __future__ import annotations

import math

import torch

from humanoid_sim.devices.feedback import DriveFeedback

# Controls' fake drive's motor encoder and gear (Epos4Slave.hpp ``Epos4Profile``: ``motorEncoderPulses``,
# ``gearNumerator``, ``gearDenominator``, as an HEJ90 reports them in 0x3010:01 and 0x3003), which its bank
# (fake_bank.cpp) keeps for every drive family.
FAKE_DRIVE_MOTOR_ENCODER_PULSES = 20480
FAKE_DRIVE_GEAR_REDUCTION = (4761, 169)


def motor_increments_per_revolution(encoder: dict | None = None) -> float:
    """The motor encoder's increments per joint revolution, ``4 · pulses · numerator / denominator`` (quadrature,
    through the gear), from a profile's ``devices.encoders.<family>`` entry: its ``motor_encoder_pulses`` and
    ``gear_reduction: [numerator, denominator]``, both or neither. Neither (or no entry): the fake drive's HEJ90
    figures."""
    encoder = encoder or {}
    given = [k for k in ("motor_encoder_pulses", "gear_reduction") if k in encoder]
    if not given:
        pulses, (numerator, denominator) = FAKE_DRIVE_MOTOR_ENCODER_PULSES, FAKE_DRIVE_GEAR_REDUCTION
    elif len(given) == 1:
        raise ValueError(f"encoder {encoder!r}: motor_encoder_pulses and gear_reduction go together")
    else:
        pulses, gear = encoder["motor_encoder_pulses"], encoder["gear_reduction"]
        if not isinstance(gear, (list, tuple)) or len(gear) != 2:
            raise ValueError(f"gear_reduction {gear!r}: expected [numerator, denominator]")
        numerator, denominator = gear
        if any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in (pulses, numerator, denominator)):
            raise ValueError(f"encoder {encoder!r}: pulses and gear must be positive integers")
    return 4.0 * pulses * numerator / denominator


class DriveReporting:
    def __init__(self, counts_per_revolution: list[int], controller_rate_hz: list[float], *, device="cpu",
                 dtype=torch.float32, jitter: bool = True, seed: int = 0,
                 motor_increments: list[float] | None = None, torque_noise_nm: list[float] | None = None):
        """``motor_increments``: per drive ``[D]``, the motor encoder's increments per joint revolution
        (:func:`motor_increments_per_revolution`); None: the fake drive's for every drive. ``torque_noise_nm``: per
        drive ``[D]``, the sigma of the Gaussian added to the applied torque in Nm; None: none."""
        self.device = torch.device(device)
        num_drives = len(counts_per_revolution)
        # float64 and Epos4Slave's order of operations, so halves round as it rounds them.
        self.cpr = torch.tensor(counts_per_revolution, device=self.device, dtype=torch.float64)  # [D]
        self.counts_per_rad = (self.cpr / (2 * math.pi)).to(dtype)
        if motor_increments is None:
            motor_increments = [motor_increments_per_revolution()] * num_drives
        if len(motor_increments) != num_drives or any(not v > 0 for v in motor_increments):
            raise ValueError(f"expected {num_drives} positive motor increments per revolution, got "
                             f"{motor_increments!r}")
        self.motor_increments = torch.tensor(motor_increments, device=self.device, dtype=torch.float64)  # [D]
        self.sample_s = torch.tensor([1.0 / r for r in controller_rate_hz], device=self.device, dtype=torch.float64)
        self.jitter = jitter
        self.torque_noise, self._noisy = self._sigma(torque_noise_nm, num_drives, dtype)
        self.generator = torch.Generator(device=self.device).manual_seed(seed)

    def _sigma(self, values, num_drives: int, dtype) -> tuple[torch.Tensor | None, bool]:
        if values is None:
            return None, False
        if len(values) != num_drives or any(not v >= 0 for v in values):
            raise ValueError(f"expected {num_drives} non-negative sigmas, got {values!r}")
        # Decided here, once, so that steady state never asks the device whether a sigma is nonzero.
        return torch.tensor(values, device=self.device, dtype=dtype), any(v > 0 for v in values)

    @classmethod
    def for_drives(cls, desc, drives: list[str], profile: dict, *, noise: bool = True, **kw) -> DriveReporting:
        """Counts per revolution and the motor encoder's increments per revolution from the profile's
        ``devices.encoders`` (per family), controller rate from the description's families. ``noise``: the torque
        noise of the profile's ``devices.feedback_noise`` (per family; none where the profile has none); False
        reports without it."""
        encoders = profile["devices"]["encoders"]
        families = [desc.drives[d].family for d in drives]
        missing = sorted(set(families) - set(encoders))
        if missing:
            raise ValueError(f"profile devices.encoders lacks families {missing}")
        measured = profile["devices"].get("feedback_noise") if noise else None
        if measured is not None:
            missing = sorted(set(families) - set(measured))
            if missing:
                raise ValueError(f"profile devices.feedback_noise lacks families {missing}")
            for family in sorted(set(families)):
                unknown = sorted(set(measured[family]) - {"torque_nm"})
                if unknown:  # velocity_dither_counts was 0x606C's, which the drives no longer report
                    raise ValueError(f"profile devices.feedback_noise.{family}: unknown keys {unknown} (only "
                                     "torque_nm; the velocity is 0x34CA, with no measured noise)")
            kw.setdefault("torque_noise_nm", [float(measured[f]["torque_nm"]) for f in families])
        kw.setdefault("motor_increments", [motor_increments_per_revolution(encoders[f]) for f in families])
        return cls([int(encoders[f]["counts_per_revolution"]) for f in families],
                   [float(desc.family(f)["controller_rate_hz"]) for f in families], **kw)

    def position(self, position_rad: torch.Tensor) -> torch.Tensor:
        counts = _round(position_rad.double() * self.cpr / (2 * math.pi))
        if self.jitter:
            counts = counts + torch.randint(-1, 2, counts.shape, generator=self.generator, device=self.device,
                                            dtype=counts.dtype)
        return (counts * (2 * math.pi) / self.cpr).to(position_rad.dtype)

    def velocity(self, velocity_rad_s: torch.Tensor) -> torch.Tensor:
        """0x34CA: whole motor-encoder increments per controller sample, in whole milli-rpm."""
        per_sample = _round(velocity_rad_s.double() * self.motor_increments / (2 * math.pi) * self.sample_s)
        rad_s = per_sample / self.sample_s * (2 * math.pi) / self.motor_increments
        milli_rpm = _round(rad_s * 60.0 / (2 * math.pi) * 1000.0)
        return (milli_rpm * (2 * math.pi) / 60_000.0).to(velocity_rad_s.dtype)

    def torque(self, torque_nm: torch.Tensor) -> torch.Tensor:
        if self._noisy:
            torque_nm = torque_nm + self.torque_noise.to(torque_nm.dtype) * self._normal(torque_nm)
        return _round(torque_nm * 1000.0) / 1000.0

    def _normal(self, like: torch.Tensor) -> torch.Tensor:
        return torch.randn(like.shape, generator=self.generator, device=self.device, dtype=like.dtype)

    def report(self, fb: DriveFeedback) -> DriveFeedback:
        """The reported quantities of physical feedback ``[..., D]`` (position already including the drive's
        offset)."""
        return DriveFeedback(self.position(fb.position_rad), self.velocity(fb.velocity_rad_s),
                             self.torque(fb.applied_torque_nm), fb.demanded_torque_nm)


def _round(x: torch.Tensor) -> torch.Tensor:
    """Halves away from zero, as C's ``lround`` and ``std::round`` (``torch.round`` rounds them to even)."""
    whole = torch.trunc(x)
    return whole + torch.where((x - whole).abs() >= 0.5, torch.sign(x), torch.zeros_like(x))
