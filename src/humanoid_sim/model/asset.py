"""Robot asset: description + profile → USD, the model the physics and host kinematics load.

Native USD profiles compose the delivered articulation through :mod:`humanoid_sim.model.usd`.
URDF profiles use the following conversion path:

1. :class:`~humanoid_sim.model.urdf.PreparedUrdf` (welds, sole boxes, collision meshes, absolute mesh paths);
2. Isaac Lab's URDF converter (``isaacsim-asset-isolated``, kitless): fixed joints merged, convex-hull
   colliders, self-collision on, no joint drives (gains are set at spawn from the plant);
3. ``physics:filteredPairs`` between bodies: the profile's contact excludes and every body pair the
   profile's self-collision sets do not pair up.

A variant with base joints (see :mod:`~humanoid_sim.model.urdf`) is a separate asset, for replays that
prescribe the base orientation. The output directory is keyed by the content digest, so a description or
profile change rebuilds. Runs in the Isaac Lab image (Linux); imports are lazy.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml

from humanoid_sim.model.description import Description
from humanoid_sim.model.urdf import BASE_JOINTS, PreparedUrdf

ASSET_SCHEMA = "humanoid-sim-asset/v1"


def load_profile(robot: str, root: Path | None = None, *, physics_overrides: dict | None = None) -> dict:
    """The robot's profile: ``profiles/defaults.yaml`` with ``profiles/<robot>.yaml`` merged over it (mappings merge
    key by key, anything else is replaced). A robot without a profile file runs on the defaults. A profile that names
    another robot's profile in ``extends`` is merged over that one (itself resolved the same way), not over the
    defaults alone: a variant of a robot states only what differs.
    Explicit ``physics_overrides`` merge last, without changing files or the caller's mapping.
    Pass the same overrides to model construction, simulation and the training plant."""
    root = root or Path(__file__).resolve().parents[3] / "profiles"
    profile = _profile_file(robot, root, ())
    profile["robot"] = robot
    if physics_overrides is not None:
        profile["physics"] = _merged(profile["physics"], copy.deepcopy(physics_overrides))
    return profile


def _profile_file(robot: str, root: Path, seen: tuple[str, ...]) -> dict:
    if robot in seen:
        raise ValueError(f"profile extends itself: {' -> '.join((*seen, robot))}")
    path = root / f"{robot}.yaml"
    if not path.is_file():
        if seen:
            raise ValueError(f"profile {seen[-1]!r} extends {robot!r}, which has no profile")
        return yaml.safe_load((root / "defaults.yaml").read_text())
    own = yaml.safe_load(path.read_text())
    if own.get("robot") != robot:
        raise ValueError(f"profile robot {own.get('robot')!r} != {robot!r}")
    base = own.pop("extends", None)
    profile = (_profile_file(base, root, (*seen, robot)) if base else
               yaml.safe_load((root / "defaults.yaml").read_text()))
    return _merged(profile, own)


def _merged(base: dict, over: dict) -> dict:
    out = dict(base)
    for key, value in over.items():
        out[key] = _merged(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def asset_key(desc: Description, profile: dict, prepared: PreparedUrdf) -> str:
    h = hashlib.sha256()
    for part in (ASSET_SCHEMA, desc.digest, json.dumps(profile["model"], sort_keys=True), prepared.digest()):
        h.update(part.encode())
    return h.hexdigest()[:16]


def default_give(desc: Description, profile: dict) -> tuple[str, ...]:
    """The joints the profile gives give to in every asset of the robot (``model.joint_give``: joint names or regexes,
    :func:`~humanoid_sim.transmissions.compliance.resolve_give`), in the description's order; empty when it names
    none."""
    patterns = profile["model"].get("joint_give") or []
    if not patterns:
        return ()
    from humanoid_sim.transmissions.compliance import resolve_give

    return resolve_give(desc, patterns)


def _give(desc: Description, profile: dict, joint_give) -> tuple[str, ...]:
    """``joint_give`` as given, or the profile's default (:func:`default_give`) for None."""
    return default_give(desc, profile) if joint_give is None else tuple(joint_give)


def asset_dir(desc: Description, profile: dict, out_root: Path, *, base_joints: bool = False,
              ankle_compliance: bool = False, joint_give: tuple[str, ...] | None = None,
              load_tilt: tuple[str, ...] = ()) -> Path:
    """Directory of the asset for this description and profile (exists only once built). ``ankle_compliance``: the
    native USD variant with crank springs; ``joint_give``: with a give behind each named drive joint
    (:mod:`humanoid_sim.transmissions.compliance`); None (the default) gives the profile's ``model.joint_give``, an
    empty tuple none; ``load_tilt``: with a load-driven tilt behind each, which replaces that joint's give (one
    compliance per joint)."""
    joint_give = _give(desc, profile, joint_give)
    if profile["model"].get("usd"):
        from humanoid_sim.model.usd import _checked_give, _checked_tilt
        from humanoid_sim.model.usd import asset_key as usd_key

        load_tilt = _checked_tilt(desc, profile, load_tilt)
        return Path(out_root) / desc.robot / usd_key(desc, profile, base_joints=base_joints,
                                                     ankle_compliance=ankle_compliance,
                                                     joint_give=_checked_give(desc, joint_give), load_tilt=load_tilt)
    _no_compliance(ankle_compliance, joint_give, load_tilt)
    prepared = PreparedUrdf(desc, profile).build(base_joints=base_joints)
    return Path(out_root) / desc.robot / asset_key(desc, profile, prepared)


def _no_compliance(ankle_compliance: bool, joint_give=(), load_tilt=()) -> None:
    if ankle_compliance or joint_give or load_tilt:
        raise ValueError("ankle compliance, joint give and load tilt need the native USD (a profile with model.usd)")


def compliance_springs(usd_path: Path) -> dict[str, str]:
    """``{crank drive: spring joint}`` of the built asset at ``usd_path``; empty for a rigid asset or a USD outside a
    built asset."""
    try:
        meta = asset_meta(usd_path)
    except FileNotFoundError:
        return {}
    return dict((meta.get("ankle_compliance") or {}).get("springs", {}))


def give_springs(usd_path: Path) -> dict[str, str]:
    """``{joint: give joint}`` of the built asset at ``usd_path`` (:mod:`humanoid_sim.transmissions.compliance`); empty
    for an asset without give or a USD outside a built asset."""
    try:
        meta = asset_meta(usd_path)
    except FileNotFoundError:
        return {}
    return dict((meta.get("joint_give") or {}).get("springs", {}))


def tilt_springs(usd_path: Path) -> dict[str, str]:
    """``{joint: tilt joint}`` of the built asset at ``usd_path`` (:mod:`humanoid_sim.transmissions.compliance`); empty
    for an asset without load tilt or a USD outside a built asset."""
    try:
        meta = asset_meta(usd_path)
    except FileNotFoundError:
        return {}
    return dict((meta.get("load_tilt") or {}).get("springs", {}))


def _body_prims(stage):
    from pxr import Usd, UsdPhysics

    return {p.GetName(): p for p in stage.Traverse(Usd.TraverseInstanceProxies())
            if p.HasAPI(UsdPhysics.RigidBodyAPI)}


def add_contact_excludes(usd_path: Path, pairs: list[list[str]]) -> list[tuple[str, str]]:
    """Author ``physics:filteredPairs`` for each named body pair; returns the pairs as prim paths."""
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))
    bodies = _body_prims(stage)
    authored = []
    for a, b in pairs:
        missing = [n for n in (a, b) if n not in bodies]
        if missing:
            raise ValueError(f"contact exclude names unknown bodies {missing}; bodies: {sorted(bodies)}")
        api = UsdPhysics.FilteredPairsAPI.Apply(bodies[a])
        api.CreateFilteredPairsRel().AddTarget(bodies[b].GetPath())
        authored.append((str(bodies[a].GetPath()), str(bodies[b].GetPath())))
    stage.GetRootLayer().Save()
    return authored


def asset_meta(usd_path: Path) -> dict:
    """``asset.json`` of the asset a built USD belongs to."""
    usd_path = Path(usd_path).resolve()
    for parent in usd_path.parents:
        meta = parent / "asset.json"
        if meta.exists():
            data = json.loads(meta.read_text())
            if (parent / data["usd"]).resolve() == usd_path:
                return data
    raise FileNotFoundError(f"{usd_path} is not inside a built asset (no asset.json)")


def plant_identity(sim, usd_path: Path) -> dict:
    """Description and delivered-asset provenance shared by replay and fitting clients."""
    usd = Path(usd_path)
    try:
        meta = asset_meta(usd)
    except FileNotFoundError:
        meta = {}
    return {**sim.desc.identity(), "description_root": str(sim.desc.root.resolve()), "usd": str(usd.resolve()),
            "asset_key": meta.get("key"), "source_usd_sha256": meta.get("source_usd_sha256"),
            "source_usd": None if sim.desc.usd_path is None else str(sim.desc.usd_path.resolve())}


def check_asset_robot(usd_path: Path, robot: str) -> None:
    """Raise when ``usd_path`` is a built asset of a robot other than ``robot``: the description of ``robot``
    supplies the joint properties, drives and poses it is driven with. A USD outside a built asset is not checked."""
    try:
        meta = asset_meta(usd_path)
        built = meta["robot"]
    except FileNotFoundError:
        return
    if built != robot:
        raise ValueError(f"{usd_path} is a {built} asset, opened for {robot!r}: pass robot={built!r}")
    desc = Description.load(robot)
    if meta.get("description_digest") != desc.digest:
        raise ValueError(f"{usd_path}: stale description; rebuild the robot asset")
    if desc.usd_path is not None and meta.get("source_usd_sha256") != desc.usd_model.digest():
        raise ValueError(f"{usd_path}: stale or missing delivered USD; rebuild the robot asset")


def build_asset(desc: Description, profile: dict, out_root: Path, *, force: bool = False,
                base_joints: bool = False, ankle_compliance: bool = False,
                joint_give: tuple[str, ...] | None = None, load_tilt: tuple[str, ...] = ()) -> Path:
    """Build (or reuse) the robot USD; returns its path. Writes ``asset.json`` with the provenance. ``joint_give``:
    None (the default) gives the profile's ``model.joint_give``, an empty tuple none."""
    joint_give = _give(desc, profile, joint_give)
    if profile["model"].get("usd"):
        from humanoid_sim.model.usd import build_asset as build_usd

        return build_usd(desc, profile, out_root, force=force, base_joints=base_joints,
                         ankle_compliance=ankle_compliance, joint_give=joint_give, load_tilt=load_tilt)
    _no_compliance(ankle_compliance, joint_give, load_tilt)
    prepared = PreparedUrdf(desc, profile).build(base_joints=base_joints)
    key = asset_key(desc, profile, prepared)
    out = Path(out_root) / desc.robot / key
    meta_path = out / "asset.json"
    if meta_path.exists() and not force:
        return out / json.loads(meta_path.read_text())["usd"]
    urdf = prepared.write(out / "robot.urdf")

    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

    conv = UrdfConverter(UrdfConverterCfg(
        asset_path=str(urdf), usd_dir=str(out / "usd"), fix_base=False, merge_fixed_joints=True,
        collision_type="Convex Hull", self_collision=True, joint_drive=None, force_usd_conversion=True))
    usd = Path(conv.usd_path)
    excludes = add_contact_excludes(usd, profile["model"].get("contact_excludes", []))
    self_excludes = add_contact_excludes(usd, prepared.self_collision_excludes())
    meta = {
        "schema": ASSET_SCHEMA, "key": key, "usd": str(usd.relative_to(out)), **desc.identity(),
        "base_joints": [name for name, _ in BASE_JOINTS] if base_joints else [],
        "welded_joints": prepared.welded,
        "sole_boxes": [{"side": s.side, "body": s.body, "replaces_mesh": s.mesh,
                        "center": s.center.tolist(), "rotation": s.rotation.tolist(),
                        "half_extents": s.half_extents.tolist()} for s in prepared.soles],
        "merged_collision_bodies": sorted(prepared.merged),
        "contact_excludes": excludes,
        "self_collision_sets": prepared.body_sets() if "self_collision" in profile["model"] else None,
        "self_collision_excludes": self_excludes,
    }
    meta_path.write_text(json.dumps(meta, indent=1))
    return usd
