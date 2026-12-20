"""Robot description: humanoid-urdf, read hash-verified, never copied.

Every robot fact this package uses comes through here: URDF, ``actuators.yaml`` (drives, signs, gains,
envelopes, linkage geometry) and the named poses the description records. The digest covers the URDF and
``actuators.yaml``; it and the description's git revision are recorded with every output so a result can be traced
to the exact description.

A robot is a directory of the description root that holds an ``actuators.yaml`` commanding its joints; its id is
the directory name (``ethrc_v1``, ``g1_29dof_rev_1_0``). A description whose joints are only observed (a
``lowstate_index`` and no command address: the Go2, which walks under Unitree's controller) is not a robot here. The ament package is the subdirectory holding the URDF that ``actuators.yaml``
names. Both actuator layouts in humanoid-urdf load: drives named by EtherCAT device with a gain table and crank
linkages (ETHRC), and one motor per joint with gains on the joint and passive terms on the motor family (Unitree).
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import subprocess
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import yaml

from humanoid_sim.transmissions.ankle import AnkleTransmission, mirror_right

# humanoid-urdf's sidecars are manifests (Controls' ethrc_ssot/description.py): apiVersion, kind, metadata, spec.
API_VERSION = "description.ethrobotics.ch/v1"

# The Unitree hands a description declares, beside its actuators.yaml (Controls' ethrc_ssot/unitree_hands.py): each
# hand's motors as its hand driver addresses them (HandCmd_ slots), not body drives.
HANDS_FILE = "unitree-hands.yaml"
# What the profile's model.unitree_hands.mode does with them: welds them at zero with every other joint actuators.yaml
# does not list, or drives each hand motor as a 1:1 drive.
HAND_MODES = ("welded", "driven")
HAND_REGION = "hand"


def robots(root: Path | None = None) -> list[str]:
    """Robot ids under a description root: its directories whose ``actuators.yaml`` commands its joints."""
    root = Path(root) if root else Description.default_root()
    found = (d for d in root.iterdir() if (d / "actuators.yaml").is_file())
    return sorted(d.name for d in found if _commanded(d / "actuators.yaml"))


def sidecar(path: Path, kind: str) -> dict:
    """The spec of a description sidecar, checked to be a ``kind`` manifest."""
    document = yaml.safe_load(path.read_text())
    if not isinstance(document, dict) or set(document) != {"apiVersion", "kind", "metadata", "spec"}:
        raise ValueError(f"{path}: not a description manifest (apiVersion, kind, metadata, spec)")
    if (document["apiVersion"], document["kind"]) != (API_VERSION, kind):
        raise ValueError(f"{path}: {document['apiVersion']} {document['kind']} != {API_VERSION} {kind}")
    if not isinstance(document["spec"], dict):
        raise ValueError(f"{path}: spec is not a mapping")
    return document["spec"]


def _commanded(actuators: Path) -> bool:
    """Whether any joint has a command address: an EtherCAT device, a LowCmd slot or a coupled drive."""
    document = sidecar(actuators, "Actuators")
    if document.get("drives"):
        return True
    return any("device" in j or "motor_index" in j for j in document.get("joints", {}).values())


@dataclass(frozen=True)
class Drive:
    """One drive (an EtherCAT drive, a Unitree motor). ``joints`` are the URDF joints it moves (two for a crank)."""

    name: str  # EtherCAT device name, or the joint name for a robot whose motors have no device names
    family: str
    joints: tuple[str, ...]
    sign: int  # device = sign * URDF joint (1:1 drives); cranks: device = sign * (shaft angle - shaft_zero_rad)
    crank: str | None  # "upper" | "lower" for linkage cranks
    effort_peak: float  # Nm at the drive output
    effort_nominal: float | None
    velocity: float  # rad/s no-load
    position_limit_device: tuple[float, float] | None  # device frame, cranks only (joints: see Joint)
    baseline_stiffness: float  # Nm/rad at the drive output
    baseline_damping: float
    motor_index: int | None = None  # slot in the backend's motor array (Unitree LowCmd), when it has one
    shaft_zero_rad: float = 0.0  # cranks: the shaft (USD joint) angle where the device reads zero

    def shaft_angle(self, device):
        """A crank's shaft (USD joint) angle at a device angle."""
        return self.sign * device + self.shaft_zero_rad

    @property
    def shaft_limits(self) -> tuple[float, float]:
        """A crank's stop interval as shaft (USD joint) angles."""
        return tuple(sorted(self.shaft_angle(float(limit)) for limit in self.position_limit_device))


@dataclass(frozen=True)
class Joint:
    name: str
    region: str
    device: str | None
    sign: int
    standing_offset_rad: float
    armature: float  # joint-space value (armature_joint for the ankle hinges)
    damping: float  # passive viscous, Nm s/rad (the joint's, else its motor family's)
    friction: float  # passive Coulomb, Nm (the joint's, else its motor family's): static, what holds a joint at rest
    effort_peak: float
    velocity: float
    dynamic_friction: float  # Coulomb friction while sliding, Nm (``dynamic_friction``, else ``friction``)
    # Give between the drive's encoder and the link (``give_stiffness_nm_per_rad``, ``give_damping_nm_s_per_rad`` on
    # the joint, else its family); None where the description records none.
    give_stiffness: float | None = None
    give_damping: float | None = None


@dataclass(frozen=True)
class Linkage:
    """Two crank drives that move two hinges together (an ETHRC ankle)."""

    side: str  # "l" | "r"
    upper: str  # crank drive names
    lower: str
    joints: tuple[str, str]  # (pitch, roll) hinges


@dataclass(frozen=True)
class UnitreeHand:
    """One Unitree hand the description declares (``unitree-hands.yaml``): its motors' joints in their HandCmd_ slot
    order, its model (the drive family of its motors) and the gains its driver sends every motor."""

    side: str  # "left" | "right"
    model: str
    joints: tuple[str, ...]
    neutral_rad: float
    stiffness: float  # Nm/rad
    damping: float  # Nm s/rad


class Description:
    def __init__(self, robot: str, root: Path):
        self.robot = robot
        self.root = root
        self.robot_dir = root / robot
        self.actuators_path = self.robot_dir / "actuators.yaml"
        if not self.actuators_path.is_file():
            raise ValueError(f"unknown robot {robot!r}; known: {robots(root)}")
        self.table = sidecar(self.actuators_path, "Actuators")
        rel = self.table["urdf"]
        packages = [d for d in sorted(self.robot_dir.iterdir()) if d.is_dir() and (d / rel).is_file()]
        if len(packages) != 1:
            raise ValueError(f"{robot}: {len(packages)} packages hold {rel}, expected one")
        self.package_dir = packages[0]
        self.urdf_path = self.package_dir / rel

    @cached_property
    def usd_path(self) -> Path | None:
        """Delivered USD selected explicitly by this robot's model profile, if any."""
        from humanoid_sim.model.asset import load_profile

        relative = load_profile(self.robot)["model"].get("usd")
        if relative is None:
            return None
        path = self.package_dir / relative
        if not path.is_file():
            raise ValueError(f"profile selects missing USD description {path}")
        return path

    @cached_property
    def usd_model(self):
        from humanoid_sim.model.usd import UsdDescription

        return None if self.usd_path is None else UsdDescription(self.usd_path)

    @staticmethod
    def default_root() -> Path:
        env = os.environ.get("HUMANOID_SIM_DESCRIPTION_ROOT")
        if env:
            return Path(env)
        return Path(__file__).resolve().parents[3] / "third_party" / "humanoid-urdf"

    @classmethod
    def load(cls, robot: str = "ethrc_v1", root: Path | None = None) -> Description:
        return cls(robot, Path(root) if root else cls.default_root())

    # -- identity ---------------------------------------------------------------------------------

    @cached_property
    def digest(self) -> str:
        """sha256 over the URDF and actuators.yaml (meshes are covered by the git revision); the runtime
        segment's definition, so a client can check it from its own checkout."""
        from humanoid_sim.runtime.abi.plant_abi import description_digest

        return description_digest(self.urdf_path, self.actuators_path)

    @cached_property
    def revision(self) -> str | None:
        try:
            return subprocess.run(["git", "-C", str(self.root), "rev-parse", "HEAD"], capture_output=True,
                                  text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    def identity(self) -> dict:
        return {"robot": self.robot, "description_digest": self.digest, "description_revision": self.revision}

    # -- hands ------------------------------------------------------------------------------------

    @cached_property
    def hands(self) -> dict[str, UnitreeHand]:
        """The Unitree hands the description declares (``unitree-hands.yaml``), by side; empty without the file."""
        path = self.robot_dir / HANDS_FILE
        if not path.is_file():
            return {}
        data = sidecar(path, "UnitreeHands")
        return {side: UnitreeHand(side=side, model=str(hand["model"]), joints=tuple(hand["motors"]),
                                  neutral_rad=float(data["neutral_rad"]), stiffness=float(data["kp_nm_per_rad"]),
                                  damping=float(data["kd_nm_s_per_rad"]))
                for side, hand in data["hands"].items()}

    @cached_property
    def hand_plant(self) -> dict | None:
        """The profile's ``model.unitree_hands`` when it drives the description's hands (``mode: driven``): the hand
        motors' passive terms, which the description does not record. None when the hands are welded (the default)."""
        from humanoid_sim.model.asset import load_profile

        cfg = load_profile(self.robot)["model"].get("unitree_hands") or {}
        mode = cfg.get("mode", "welded")
        if mode not in HAND_MODES:
            raise ValueError(f"{self.robot}: model.unitree_hands.mode {mode!r}; expected one of {HAND_MODES}")
        if mode == "welded":
            return None
        if not self.hands:
            raise ValueError(f"{self.robot}: the profile drives Unitree hands and the description declares none "
                             f"({HANDS_FILE})")
        for key, positive in (("armature_kg_m2", True), ("viscous_damping_nm_s_per_rad", False), ("friction_nm", False)):
            value = cfg.get(key)
            if value is None or not math.isfinite(float(value)) or float(value) < 0 or (positive and float(value) == 0):
                raise ValueError(f"{self.robot}: model.unitree_hands.{key} {value!r} must be finite and "
                                 f"{'positive' if positive else 'non-negative'}")
        return cfg

    @cached_property
    def hand_joints(self) -> dict[str, dict[str, float]]:
        """The URDF limits (``lower``, ``upper`` rad, ``effort`` Nm, ``velocity`` rad/s) of each driven hand motor's
        joint, by joint in hand and slot order; empty while the hands are welded."""
        if self.hand_plant is None:
            return {}
        import xml.etree.ElementTree as ET

        urdf = {j.get("name"): j for j in ET.parse(self.urdf_path).getroot().findall("joint")}
        out = {}
        for hand in self.hands.values():
            for name in hand.joints:
                joint = urdf.get(name)
                if joint is None or joint.get("type") != "revolute" or joint.find("limit") is None:
                    raise ValueError(f"{self.robot}: hand motor {name} is no limited revolute joint of the URDF")
                if name in self.table["joints"]:
                    raise ValueError(f"{self.robot}: {name} is both a body drive (actuators.yaml) and a hand motor")
                limit = joint.find("limit")
                out[name] = {key: float(limit.get(key)) for key in ("lower", "upper", "effort", "velocity")}
        return out

    @property
    def hand_families(self) -> set[str]:
        """Drive families of the driven hand motors (their hands' models), which actuators.yaml does not list."""
        return {hand.model for hand in self.hands.values()} if self.hand_plant is not None else set()

    @cached_property
    def model_revision(self) -> str:
        """The first 16 hex of the URDF's sha256: the model identity Controls computes and a capture records."""
        return hashlib.sha256(self.urdf_path.read_bytes()).hexdigest()[:16]

    @property
    def calibration_revision(self) -> str | None:
        """The joint-zero calibration the description's coordinates are in (``calibration_revision``); None
        when it states none."""
        value = self.table.get("calibration_revision")
        if value is None:
            return None
        if not isinstance(value, str) or not value:
            raise ValueError(f"{self.actuators_path}: calibration_revision must be a nonempty string")
        return value

    # -- inventory --------------------------------------------------------------------------------

    @cached_property
    def unactuated_joints(self) -> frozenset[str]:
        """The URDF's movable joints without an actuators.yaml entry (a G1's head seat), which the asset build
        welds at zero (``model.weld_unlisted_joints``)."""
        import xml.etree.ElementTree as ET

        movable = {j.get("name") for j in ET.parse(self.urdf_path).getroot().findall("joint") if j.get("type") != "fixed"}
        return frozenset(movable - set(self.joints))

    @cached_property
    def joints(self) -> dict[str, Joint]:
        out = {}
        families = self.table.get("families", {})
        for name, j in self.table["joints"].items():
            family = families.get(j.get("family"), {})

            def value(key, j=j, family=family, name=name):
                v = j.get(key, family.get(key))
                if v is None:
                    raise ValueError(f"{name}: no {key!r} on the joint or its family")
                return float(v)

            def optional(key, j=j, family=family, name=name):
                v = j.get(key, family.get(key))
                if v is not None and not (math.isfinite(float(v)) and float(v) > 0):
                    raise ValueError(f"{name}: {key} {v!r} must be finite and positive")
                return None if v is None else float(v)

            friction = value("friction")
            # A family's dynamic friction goes with the family's static one, never with a joint's own.
            own = "friction" in j
            dynamic = float(j.get("dynamic_friction", friction if own else family.get("dynamic_friction", friction)))
            if not 0.0 <= dynamic <= friction:
                raise ValueError(f"{name}: dynamic_friction {dynamic} outside [0, friction {friction}]")
            out[name] = Joint(
                name=name, region=j["region"], device=j.get("device", name), sign=int(j["sign"]),
                standing_offset_rad=float(j.get("standing_offset_rad", 0.0)),
                armature=float(j["armature_joint"]) if "armature_joint" in j else value("armature"),
                damping=value("damping"), friction=friction,
                effort_peak=value("effort"), velocity=float(j["velocity"]), dynamic_friction=dynamic,
                give_stiffness=optional("give_stiffness_nm_per_rad"), give_damping=optional("give_damping_nm_s_per_rad"),
            )
        plant = self.hand_plant
        for name, limit in self.hand_joints.items():
            friction = float(plant["friction_nm"])
            out[name] = Joint(
                name=name, region=HAND_REGION, device=name, sign=1, standing_offset_rad=0.0,
                armature=float(plant["armature_kg_m2"]), damping=float(plant["viscous_damping_nm_s_per_rad"]),
                friction=friction, effort_peak=limit["effort"], velocity=limit["velocity"], dynamic_friction=friction,
            )
        return out

    def preset_pose(self, preset_id: str) -> dict[str, float]:
        """URDF joint positions (rad) of a named preset in the robot's ``position-presets.yaml``; joints the preset
        does not list stay at zero (its ``base: zero``)."""
        path = self.robot_dir / "position-presets.yaml"
        data = sidecar(path, "PositionPresets")
        preset = next((p for p in data["presets"] if p["preset_id"] == preset_id), None)
        if preset is None:
            raise ValueError(f"{path} has no preset {preset_id!r}")
        if preset.get("base", "zero") != "zero":
            raise ValueError(f"{preset_id}: only presets based on zero are supported")
        unknown = sorted(set(preset["positions_rad"]) - set(self.joints))
        if unknown:
            raise ValueError(f"{preset_id} names joints the description lacks: {unknown}")
        return {n: float(preset["positions_rad"].get(n, 0.0)) for n in self.joints}

    @cached_property
    def drives(self) -> dict[str, Drive]:
        """All drives: the 1:1 joint drives in joint order, the driven hand motors (hand and slot order), then the
        linkage cranks (description order).

        A joint with a ``device`` field is driven by that EtherCAT device (``device: null``: by linkage cranks
        under ``drives:``); a joint without one has its own motor, named after the joint. Baseline gains come from
        ``baseline_position_gains`` (by device) when the description has that table, else from the joint."""
        gains = self.table.get("baseline_position_gains")

        def gain(device, entry):
            if gains is not None:
                if device not in gains:
                    raise ValueError(f"no baseline_position_gains for {device}")
                return float(gains[device]["stiffness"]), float(gains[device]["damping"])
            return float(entry["baseline_stiffness"]), float(entry["baseline_damping"])

        out = {}
        for name, j in self.table["joints"].items():
            j = self.actuator_values(j)
            device = j.get("device", name)
            if device is None:
                continue
            k, d = gain(device, j)
            out[device] = Drive(
                name=device, family=j["family"], joints=(name,), sign=int(j["sign"]), crank=None,
                effort_peak=float(j["effort"]),
                effort_nominal=float(j["effort_nominal"]) if "effort_nominal" in j else None,
                velocity=float(j["velocity"]), position_limit_device=None, baseline_stiffness=k, baseline_damping=d,
                motor_index=int(j["motor_index"]) if "motor_index" in j else None,
            )
        # A hand motor is named after its joint, in the joint frame (its driver's q is the URDF angle), with the gains
        # the hand's driver sends as its baseline and the URDF's torque and speed.
        for hand in self.hands.values() if self.hand_plant is not None else ():
            for name in hand.joints:
                limit = self.hand_joints[name]
                out[name] = Drive(
                    name=name, family=hand.model, joints=(name,), sign=1, crank=None, effort_peak=limit["effort"],
                    effort_nominal=None, velocity=limit["velocity"], position_limit_device=None,
                    baseline_stiffness=hand.stiffness, baseline_damping=hand.damping,
                )
        for device, d in self.table.get("drives", {}).items():
            d = self.actuator_values(d)
            k, dmp = gain(device, d)
            # Native USD cranks are USD shaft joints, read through the device frame; elsewhere the frames coincide.
            missing = [key for key in ("shaft_sign", "shaft_zero_rad") if key not in d]
            if self.usd_path is not None and missing:
                raise ValueError(f"native crank {device} lacks {', '.join(missing)} in actuators.yaml")
            out[device] = Drive(
                name=device, family=d["family"], joints=tuple(d["joints"]), sign=int(d.get("shaft_sign", 1)),
                crank=d["crank"], shaft_zero_rad=float(d.get("shaft_zero_rad", 0.0)),
                effort_peak=float(d["effort"]),
                effort_nominal=float(d["effort_nominal"]) if "effort_nominal" in d else None,
                velocity=float(d["velocity"]), position_limit_device=tuple(d["position_limit"]),
                baseline_stiffness=k, baseline_damping=dmp,
            )
        missing = set(gains or ()) - set(out)
        if missing:
            raise ValueError(f"baseline gains for unknown drives: {sorted(missing)}")
        return out

    @cached_property
    def linkages(self) -> list[Linkage]:
        """The crank linkages, one per pair of hinges: the ETHRC ankles (left first); empty for a robot without."""
        out = []
        for side in ("l", "r"):
            joints = (tuple(self.ankle_model.payload["sides"][side]["joint_names"]) if self.usd_path else
                      (f"foot_pitch_{side}", f"foot_roll_{side}"))
            by_crank = {d.crank: d.name for d in self.drives.values() if d.crank and set(d.joints) == set(joints)}
            if by_crank:
                if set(by_crank) != {"upper", "lower"}:
                    raise ValueError(f"linkage {side}: cranks {sorted(by_crank)}, expected upper and lower")
                out.append(Linkage(side, by_crank["upper"], by_crank["lower"], joints))
        cranks = {d.name for d in self.drives.values() if d.crank}
        if cranks != {c for lk in out for c in (lk.upper, lk.lower)}:
            raise ValueError(f"crank drives outside an ankle linkage: {sorted(cranks)}")
        return out

    def braking_limit(self, drive: str) -> float:
        """The torque a drive holds against the motion: its family's ``braking_peak`` where the description states
        one, never above the drive's ``effort`` (Controls' ``ethrc_ssot.torque_envelope.braking_limit``)."""
        d = self.drives[drive]
        return min(float(self.family_value(d.family, "braking_peak", d.effort_peak)), d.effort_peak)

    def drive_delay_ns(self, family: str) -> int | None:
        """A motor family's ``drive_delay_s`` in integer ns: the controller's APPLIED acknowledgement to the drive's
        position demand starting to move. None when the description records none for the family."""
        if family not in self.table.get("families", {}):
            if family in self.hand_families:
                return None  # the description records no hand motor timing
            raise ValueError(f"{self.robot}: no drive family {family!r}")
        value = self.family_value(family, "drive_delay_s")
        if value is None:
            return None
        value = float(value)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{self.robot}: {family} drive_delay_s {value!r} must be finite and non-negative")
        return round(value * 1e9)

    def control_period_ns(self) -> int | None:
        """The robot's bus cycle (``backend.control_period_s``) in integer ns: one exchange of its controller with
        its drives. None when the description records none."""
        value = self.table.get("backend", {}).get("control_period_s")
        if value is None:
            return None
        value = float(value)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{self.robot}: backend control_period_s {value!r} must be finite and positive")
        return round(value * 1e9)

    def current_limit_torque_nm(self, drive: str) -> float | None:
        """The torque at a drive's output current limit (``max_current_a``, EPOS4 ``0x3001:02``), or None when its
        family records no current figures. Modeled: the output torque per ampere is taken from the family's nominal
        pair, ``effort_nominal / nominal_current_a`` (the gear of the drive's own object 0x3003 is not in the
        description)."""
        d = self.drives[drive]
        keys = ("max_current_a", "nominal_current_a")
        if d.effort_nominal is None or any(self.family_value(d.family, k) is None for k in keys):
            return None
        maximum, nominal = (float(self.family_value(d.family, k)) for k in keys)
        if not (math.isfinite(maximum) and math.isfinite(nominal) and maximum > 0 and nominal > 0):
            raise ValueError(f"{self.robot}: {d.family} current figures must be finite and positive")
        return maximum * d.effort_nominal / nominal

    def winding_time_constant_ns(self, drive: str) -> int | None:
        """The thermal time constant of a drive's motor winding (the family's ``winding_time_constant_s``, EPOS4
        ``0x3001:04``) in integer ns, which sets how long the drive holds a current above its nominal one. None when
        the family records none."""
        family = self.drives[drive].family
        value = self.family_value(family, "winding_time_constant_s")
        if value is None:
            return None
        value = float(value)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{self.robot}: {family} winding_time_constant_s {value!r} must be finite and positive")
        return round(value * 1e9)

    def family_value(self, family: str, key: str, default=None):
        """A motor family's ``key``, or ``default`` when the family does not record it."""
        return self.table.get("families", {}).get(family, {}).get(key, default)

    def actuator_values(self, entry: dict) -> dict:
        """Resolve torque ratings from the family, keeping an actuator's explicit overrides."""
        family = self.table.get("families", {}).get(entry.get("family"), {})
        return {**{key: family[key] for key in ("effort", "effort_nominal") if key in family}, **entry}

    def calibration_travel(self, name: str) -> tuple[float, float]:
        """Simulated travel in URDF (calibration) radians: the recorded mechanical stop where there is one,
        else the position limit. Same rule as Controls ``ethrc_ssot/joint_travel.py``. An ankle hinge has no limit
        of its own: its travel is the axis hull of what its cranks' stops allow (``ankle_model.bounds``). A hand motor's
        joint travels its URDF limits."""
        if name in self.hand_joints:
            return self.hand_joints[name]["lower"], self.hand_joints[name]["upper"]
        entry = self.table["joints"][name]
        linkage = next((lk for lk in self.linkages if name in lk.joints), None)
        if linkage is not None:
            return self._ankle_bounds(linkage.side)[linkage.joints.index(name)]
        offset = float(entry.get("standing_offset_rad", 0.0))
        lo, hi = (float(b) + offset for b in entry["position_limit"])
        stop = entry.get("mechanical_stop_calibration_rad")
        if stop is None:
            return lo, hi
        stop_lo = lo if stop[0] is None else float(stop[0])
        stop_hi = hi if stop[1] is None else float(stop[1])
        if stop_lo > lo or stop_hi < hi:
            raise ValueError(f"{name}: mechanical stop lies inside the position limit")
        return stop_lo, stop_hi

    def link_names(self) -> set[str]:
        import xml.etree.ElementTree as ET

        if self.usd_model is not None:
            return set(self.usd_model.bodies) | {p.GetName() for p in self.usd_model.stage.Traverse()
                                                if p.GetCustomDataByKey("fusion2usd:sensor")}
        return {link.get("name") for link in ET.parse(self.urdf_path).getroot().findall("link")}

    def _imu_joint(self):
        import xml.etree.ElementTree as ET

        joint = next((j for j in ET.parse(self.urdf_path).getroot().findall("joint")
                      if j.get("name") == "imu_joint"), None)
        if joint is None:
            raise ValueError(f"{self.urdf_path.name} has no imu_joint")
        return joint

    def imu_link(self) -> str:
        """The IMU's own link: the child of the URDF's ``imu_joint``."""
        if self.usd_model is not None:
            return self.usd_model.imu_frame()
        child = self._imu_joint().find("child")
        if child is None:
            raise ValueError(f"{self.urdf_path.name}: imu_joint has no child")
        return child.get("link")

    def imu_mount(self) -> tuple[str, tuple[float, ...], tuple[float, ...]]:
        """The IMU's parent link and its pose there (xyz in m, URDF rpy in rad): the URDF's ``imu_joint``."""
        if self.usd_model is not None:
            return self.usd_model.imu_mount()
        joint = self._imu_joint()
        origin = joint.find("origin")
        xyz = tuple(float(v) for v in origin.get("xyz", "0 0 0").split())
        rpy = tuple(float(v) for v in origin.get("rpy", "0 0 0").split())
        return joint.find("parent").get("link"), xyz, rpy

    def torque_speed(self, family: str) -> list[tuple[float, float]]:
        return [tuple(p) for p in self.table["families"][family]["torque_speed"]]

    def drive_torque_speed(self, drive: str) -> list[tuple[float, float]]:
        """A drive's torque-speed curve, (speed rad/s, torque Nm) points: its family's. A hand motor, whose family the
        description does not list, gives its URDF effort up to its URDF velocity and none beyond (modeled)."""
        d = self.drives[drive]
        if drive in self.hand_joints:
            return [(0.0, d.effort_peak), (d.velocity, d.effort_peak)]
        return self.torque_speed(d.family)

    def family(self, family: str) -> dict:
        return self.table["families"][family]

    # -- ankle ------------------------------------------------------------------------------------

    def ankle_geometry(self, side: str) -> dict:
        if self.usd_path is not None:
            return {**self.ankle_model.payload["sides"][side]["geometry"],
                    "pitch_axis": [0, 1, 0], "roll_axis": [1, 0, 0]}
        right = self.table["ankle_model"]["right_geometry"]
        return right if side == "r" else mirror_right(right)

    def ankle_kinematic_sign(self, side: str) -> list[int]:
        if self.usd_path is not None:
            return [1, 1]
        return [int(s) for s in self.table["ankle_model"]["semantic_to_kinematic_sign"][side]]

    def ankle_neutral(self, side: str) -> list[float]:
        """Joint angles (pitch, roll) of the linkage neutral, where both cranks read zero."""
        if self.usd_path is not None:
            return self.ankle_model.neutral(side).tolist()
        return [float(v) for v in self.table["ankle_model"]["semantic_neutral_rad"][side]]

    def ankle_transmission(self, side: str, *, device="cpu", dtype=None) -> AnkleTransmission:
        import torch

        native = self.usd_path is not None
        cranks = [self.drives[name] for name in self.ankle_cranks(side)] if native else []
        return AnkleTransmission(self.ankle_geometry(side), self.ankle_kinematic_sign(side),
                                 (0.0, 0.0) if native else self.ankle_neutral(side),
                                 native_angles=native, device=device, dtype=dtype or torch.float32,
                                 crank_sign=[d.sign for d in cranks] if native else (1, 1),
                                 crank_zero=[d.shaft_zero_rad for d in cranks] if native else (0.0, 0.0))

    def ankle_cranks(self, side: str) -> tuple[str, str]:
        """(upper, lower) crank drive names of one side."""
        linkage = next((lk for lk in self.linkages if lk.side == side), None)
        if linkage is None:
            raise ValueError(f"{self.robot} has no ankle linkage on side {side!r}")
        return linkage.upper, linkage.lower

    def _ankle_bounds(self, side: str):
        cache = self.__dict__.setdefault("_ankle_bounds_cache", {})
        if side not in cache:
            cache[side] = self.ankle_model.bounds(side)
        return cache[side]

    @cached_property
    def ankle_model(self):
        """humanoid-urdf's ``AnkleModel`` for this description: the cranks' stops and what they allow."""
        if self.usd_path is not None:
            return self.ankle_model_module().load(self.actuators_path, self.usd_path)
        return self.ankle_model_module().load(self.actuators_path)

    def ankle_model_module(self):
        """humanoid-urdf's own ``ankle_model`` module (numpy reference), loaded from the submodule."""
        path = self.package_dir / self.package_dir.name / "ankle_model.py"
        spec = importlib.util.spec_from_file_location(f"_hu_ankle_model_{self.robot}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
