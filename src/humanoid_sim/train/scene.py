"""Isaac Lab scene and simulation configs for training with this robot.

:func:`robot_scene_cfg` gives an ``InteractiveSceneCfg`` with:

* ``robot``: the built asset as an articulation (constant solver PD, the description's passive properties);
* ``imu``: Isaac Lab's IMU sensor at the description's mount (``imu_joint``), raw sensor-frame values;
* ``contacts``: a contact sensor on every body (net forces with history, air time);
* ``ground``: the flat ground at the profile's friction, unless a ``terrain`` config is given;
* ``static_boxes``: with ``scene`` (:class:`~humanoid_sim.world.boxes.StaticBoxes`), a room's walls and furniture
  as static boxes that every env collides with. Every env's robot then starts at the world origin, the scene's
  spawn point (each env is its own solver world, so robots at one spot never touch).
* ``static_hulls``: with ``collision`` (:class:`~humanoid_sim.world.hulls.StaticHulls`), the room's collision as
  convex pieces fitted to its scan; the boxes then stay for rays and drawing and do not collide.
* ``moving_objects`` and ``free_objects``: with ``objects`` (:class:`~humanoid_sim.world.objects.WorldObjects`), bodies
  on scripted paths and bodies the robot can push, one set per env, in the env's frame. Drive the moving ones with
  :class:`~humanoid_sim.world.objects.ObjectsDriver` (``update(plant.t_ns)`` before each physics step).

The robot's default state is upright, its lowest sole corner on the ground
(:func:`~humanoid_sim.model.kinematics.standing_base_height`), so ``reset_scene_to_default`` puts it on its feet,
in one of two poses (``pose``):

* ``"home"`` (default): the description's home pose (:attr:`~humanoid_sim.model.description.Description.home_pose`),
  the pose the CAD is exported in: legs straight, both soles level and at the same height.
* ``"standing"``: the description's standing pose, every joint at its standing offset (the V1's are 0, which makes
  it the home pose).

The articulation's ``data.default_joint_pos`` holds the chosen pose, for a task's action offsets.

:func:`robot_sim_cfg` gives the ``SimulationCfg``: one physics step per period on a Newton solver (``mjwarp`` or
``kamino``), from the profile. humanoid-learning builds its environment config from these and steps the plant through
:class:`~humanoid_sim.train.plant.RobotPlant`. Isaac Lab is imported lazily.

Build the environment (or scene) inside :func:`robot_build`: it adds what the profile asks of the solver model and
Newton cannot import from the USD, the ankle cranks' stops (``physics.mjwarp.ankle_stops``,
:mod:`~humanoid_sim.physics.crank_stops`). :class:`~humanoid_sim.train.plant.RobotPlant` refuses a model built
without it.
"""

from __future__ import annotations

import math
from pathlib import Path

from humanoid_sim.model.asset import check_asset_robot, load_profile
from humanoid_sim.model.description import Description
from humanoid_sim.model.poses import POSES, STANDING_CLEARANCE_M, initial_pose
from humanoid_sim.physics.isaaclab import contact_sensor_cfg, imu_sensor_cfg
from humanoid_sim.physics.joint_properties import JointProperties
from humanoid_sim.world.boxes import StaticBoxes
from humanoid_sim.world.hulls import StaticHulls, add_room
from humanoid_sim.world.objects import WorldObjects

__all__ = ["POSES", "STANDING_CLEARANCE_M", "initial_pose", "plant_joint_properties", "robot_build", "robot_scene_cfg",
           "robot_sim_cfg"]


def plant_joint_properties(robot: str = "ethrc_v1") -> JointProperties:
    """The solver properties of the description's joints (constant PD ``k0, d0``, passive terms, limits)."""
    from humanoid_sim.core import PlantCfg, PlantCore
    from humanoid_sim.physics.joint_properties import joint_properties

    desc = Description.load(robot)
    joints = list(desc.joints)
    if load_profile(robot)["model"].get("ankle_representation") == "native":
        from humanoid_sim.transmissions.drive_map import native_joint_names

        physical = native_joint_names(desc)
        return joint_properties(PlantCore(desc, joints, 1, PlantCfg(robot=robot), solver_joint_names=physical),
                                physical)
    return joint_properties(PlantCore(desc, joints, 1, PlantCfg(robot=robot)), joints)


def initial_joint_positions(desc, pose: dict[str, float]) -> dict[str, float]:
    """Complete semantic defaults with native crank and ball DOFs, if present."""
    if desc.usd_path is None:
        return dict(pose)
    import torch

    from humanoid_sim.model.native_state import NativeState

    q = torch.tensor([[pose[n] for n in desc.joints]], dtype=torch.float64)
    values, _ = NativeState(desc).dofs(q, torch.zeros_like(q))
    return {name: float(value[0]) for name, value in values.items()}


def robot_scene_cfg(num_envs: int, usd: Path, *, robot: str = "ethrc_v1", env_spacing: float | None = None,
                    terrain=None, ground_friction: float | None = None, imu: bool = True, contacts: bool = True,
                    self_collision: bool | None = None, pose: str | None = None, scene: StaticBoxes | None = None,
                    objects: WorldObjects | None = None, physics_overrides: dict | None = None,
                    collision: StaticHulls | None = None, room=None):
    """Scene config with the robot, its sensors and the ground (or ``terrain``, an Isaac Lab
    ``TerrainImporterCfg``), the robot on its feet in ``pose`` (see :data:`POSES`; ``"home"`` by default), ``scene``'s
    static boxes, a room's convex ``collision`` pieces (the boxes then do not collide) and ``objects`` (moving and
    free bodies, none by default). A ``room`` (:class:`~humanoid_sim.world.room.Room`) gives the boxes and pieces in
    place of ``scene`` and ``collision``, and its spawn point the robot's heading and, unless ``pose`` is given, its
    pose.
    With robot friction randomized, pass ``ground_friction=0``: the solver takes the larger friction of the two
    shapes in contact; the boxes and pieces take the ground's friction. ``env_spacing`` defaults to 2.5 m, and to 0
    with a ``scene`` or ``collision``, which allow no other and no ``terrain``."""
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.utils import configclass

    from humanoid_sim.physics.isaaclab import articulation_cfg, compliance_gains, ground_cfg

    check_asset_robot(usd, robot)
    yaw = 0.0
    if room is not None:
        if scene is not None or collision is not None:
            raise ValueError("a room holds the boxes and pieces: no scene or collision with it")
        scene, collision, yaw = room.boxes, room.hulls, room.spawn.yaw_rad
        pose = pose or room.spawn.pose
    pose = pose or "home"
    in_room = room is not None or scene is not None or collision is not None
    if in_room and terrain is not None:
        raise ValueError("a scene's boxes stand on the flat ground: no terrain with them")
    if in_room and env_spacing not in (None, 0.0):
        raise ValueError("a scene's robots start at its spawn point, the world origin: env_spacing 0")
    env_spacing = (0.0 if in_room else 2.5) if env_spacing is None else env_spacing
    profile = load_profile(robot, physics_overrides=physics_overrides)
    q, height = initial_pose(usd, robot, pose)
    props = plant_joint_properties(robot)
    names = list(Description.load(robot).joints)
    initial = initial_joint_positions(Description.load(robot), {name: float(q[i]) for i, name in enumerate(names)})

    @configclass
    class RobotSceneCfg(InteractiveSceneCfg):
        pass

    # Crank springs and joint give of an asset built with them
    springs = compliance_gains(usd, profile["physics"], Description.load(robot))
    cfg = RobotSceneCfg(num_envs=num_envs, env_spacing=env_spacing, replicate_physics=True)
    cfg.robot = articulation_cfg(
        usd, props, base_height_m=height + STANDING_CLEARANCE_M, contact_sensors=contacts,
        self_collision=profile["physics"]["self_collision"] if self_collision is None else self_collision,
        joint_pos=[initial[n] for n in props.names], springs=springs or None)
    cfg.robot.init_state.joint_pos = {f"^{name}$": value for name, value in {**initial, **dict.fromkeys(springs, 0.0)}.items()}
    if yaw:
        cfg.robot.init_state.rot = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))  # x y z w
    friction = profile["model"]["ground_friction"] if ground_friction is None else ground_friction
    if terrain is not None:
        cfg.terrain = terrain
    else:
        cfg.ground = ground_cfg(friction)
    add_room(cfg, scene, collision, friction=friction)
    from humanoid_sim.world.objects import add_objects

    add_objects(cfg, objects)
    if imu:
        cfg.imu = imu_sensor_cfg(robot)
    if contacts:
        cfg.contacts = contact_sensor_cfg()
    return cfg


def robot_sim_cfg(robot: str = "ethrc_v1", *, device: str = "cuda:0", solver: str | None = None,
                  physics_overrides: dict | None = None, visualizers=None):
    """``SimulationCfg`` with the profile's physics period and the settings of ``solver`` (the profile's if None)."""
    from humanoid_sim.physics.isaaclab import simulation_cfg

    physics = load_profile(robot, physics_overrides=physics_overrides)["physics"]
    return simulation_cfg(physics, device=device, period_s=int(physics["period_ns"]) / 1e9, solver=solver,
                          visualizers=visualizers)


def robot_build(robot: str = "ethrc_v1", *, solver: str | None = None, physics_overrides: dict | None = None):
    """Context to build the environment or scene in: the solver model gets the ankle cranks' stops when the profile
    asks for them, and optionally collapses fixed joints
    (:func:`~humanoid_sim.physics.model_build.model_build`). ``solver``: as for
    :func:`robot_sim_cfg`."""
    from humanoid_sim.physics.model_build import model_build

    return model_build(robot, load_profile(robot, physics_overrides=physics_overrides)["physics"], solver)
