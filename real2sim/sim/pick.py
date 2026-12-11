"""The scripted pick at the hangar's table station in humanoid-sim: the G1 on a welded base, its right Dex3-1 hand
driven, picks the station's prop off the table, lifts it and holds it, from a saved scene (``build_station.py``).

    python real2sim/sim/pick.py --scene outputs/real2sim/station/station.json --out outputs/real2sim/pick/run_0
    python real2sim/sim/pick.py --scene ... --out ... --render    # with Kit: head cameras and two observers
    python real2sim/sim/pick.py --scene ... --out ... --layers rest    # with Kit: what composite.py compares

Physics is Isaac Lab on Newton, MJWarp at a 5 ms period (RK4, the profile's solver settings, a contact pool of 256),
the robot on the fixed base the RTX sensor session uses (``SensorSession``: welded at the spawn point in its home
pose, feet just above the floor). Every 20 ms the runner submits a PD demand at the drives' baseline gains: the plan's
waist and arm targets (``pick_plan.py``) plus an integral of their error (the arm's sag under gravity and the prop's
weight), the plan's finger targets as they are. It reads the prop's pose and the contact force between each robot
body and the prop (a Newton contact sensor filtered on the prop) every tick.

Success: at the end of the hold the prop's base is at least 8 cm above the table and the thumb and a finger touch it.
The run writes ``result.json`` (the outcome, the final pose, the contacts, the settings) and ``trace.npz`` (every
tick); with ``--render``, JPEG frames of every camera stream it shows (``frames/<stream>/``) and PNG stills.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

from pick_plan import ARM_JOINTS, HAND_JOINTS, ROBOT, Grip, PickTiming, plan_pick  # noqa: E402

PERIOD_NS = 5_000_000  # physics period, every solver (5 ms)
CONTROL_NS = 20_000_000  # a new demand every 20 ms
# Merged over the profile's physics block: the period, and a contact pool for the hand, prop, table and robot.
PHYSICS = {"period_ns": PERIOD_NS, "mjwarp": {"nconmax": 256, "njmax": 1200}}
INTEGRAL_GAIN = 0.1  # of the arm's joint error added to its target each control tick
INTEGRAL_LIMIT_RAD = 0.3
CONTACT_N = 0.05  # a body touches the prop above this contact force
LIFT_SUCCESS_M = 0.08  # the prop's base above the table at the end
CONTACT_SENSOR = "prop_contacts"
# Observers (world frame, the spawn point at the origin): eye and target, m. Front: across the table, looking back
# at the robot; back: over its right shoulder, looking at the table and the hangar beyond.
OBSERVERS = {"observer_front": ((1.30, -1.05, 1.45), (0.25, -0.10, 0.85)),
             "observer_back": ((-0.75, -0.80, 1.55), (0.50, -0.05, 0.80))}
OBSERVER_SIZE = (960, 540)
LAYERS_AT_NS = 900_000_000  # --layers: the prop at rest, before the reach (PickTiming.settle)
STILL_STREAMS = (("sim-d435", "rgb"), ("sim-zed", "left"))


def look_at_xyzw(eye, target) -> tuple[float, float, float, float]:
    """The orientation (x, y, z, w) of a camera in Isaac Lab's world convention (x forward, z up) at ``eye`` looking at
    ``target``."""
    from humanoid_sim.sensors.geometry import quat_xyzw

    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f)
    left = np.cross([0.0, 0.0, 1.0], f)
    left /= np.linalg.norm(left)
    up = np.cross(f, left)
    return quat_xyzw(np.stack([f, left, up], axis=1))


def load_scene(path: Path) -> dict:
    """The station's manifest (``build_station.py``), its file paths resolved."""
    scene = json.loads(path.read_text())
    if scene.get("schema") != "real2sim-station/v1":
        raise ValueError(f"{path}: not a station manifest")
    for key in ("room", "objects"):
        scene[key] = str((path.parent / scene[key]).resolve())
    return scene


def contact_sensor():
    """Contact forces between every robot body and the first free object (the prop)."""
    from isaaclab.sensors import ContactSensorCfg

    from humanoid_sim.physics.isaaclab import ROBOT_PRIM
    from humanoid_sim.world.objects import OBJECTS_PRIM

    return ContactSensorCfg(prim_path=f"{ROBOT_PRIM}/Geometry/.*", filter_prim_paths_expr=[f"{OBJECTS_PRIM}/free_0000"],
                            history_length=1, track_air_time=False)


def observer_cameras(usd: Path, pelvis_z: float, depth: bool = False) -> dict:
    """The observers as Isaac Lab cameras on the welded pelvis (the pelvis at the origin, ``pelvis_z`` up)."""
    import isaaclab.sim as sim_utils
    from isaaclab.sensors.camera import CameraCfg
    from isaaclab_physx.renderers import IsaacRtxRendererCfg

    from humanoid_sim.sensors.rtx import ROBOT_PRIM, body_paths

    pelvis = body_paths(usd, {"pelvis"})["pelvis"]
    out = {}
    for name, (eye, target) in OBSERVERS.items():
        pos = (eye[0], eye[1], eye[2] - pelvis_z)
        out[name] = CameraCfg(
            prim_path=f"{ROBOT_PRIM}/{pelvis}/{name}", update_period=0.0, width=OBSERVER_SIZE[0],
            height=OBSERVER_SIZE[1], data_types=["rgb", *(["distance_to_image_plane"] if depth else [])],
            spawn=sim_utils.PinholeCameraCfg(focal_length=16.0, clipping_range=(0.05, 1000.0)),
            offset=CameraCfg.OffsetCfg(pos=pos, rot=look_at_xyzw(eye, target), convention="world"),
            renderer_cfg=IsaacRtxRendererCfg())
    return out


def patch_sim_core(entities: dict, yaw_rad: float = 0.0) -> None:
    """Make every SimCore built from here on (the sensor session builds its own) step at :data:`PHYSICS`, carry
    ``entities`` too and start the robot turned by ``yaw_rad``. humanoid-sim's SimCore takes the first two; the session
    does not pass them through, and both leave a room's spawn heading to the caller."""
    import humanoid_sim.physics.isaaclab as backend
    import humanoid_sim.sim as sim_module

    if yaw_rad:
        straight = backend.articulation_cfg

        def turned(*args, **kwargs):
            cfg = straight(*args, **kwargs)
            cfg.init_state.rot = (0.0, 0.0, math.sin(yaw_rad / 2), math.cos(yaw_rad / 2))  # x y z w
            return cfg

        backend.articulation_cfg = turned

    base = sim_module.SimCore
    if getattr(base, "_station", False):
        return

    class StationSimCore(base):
        _station = True

        def __init__(self, *args, entities=None, physics_overrides=None, **kwargs):
            if physics_overrides:
                raise ValueError("the station sets the physics overrides")
            super().__init__(*args, entities={**(entities or {}), **station_entities}, physics_overrides=PHYSICS,
                             **kwargs)

    station_entities = dict(entities)
    sim_module.SimCore = StationSimCore


class Pick:
    """One pick in a built simulation (``sim``: a SimCore with the prop and the contact sensor)."""

    def __init__(self, sim, plan, home_q, prop_height_m: float, table_top_m: float, pelvis_w):
        import torch

        from humanoid_sim.devices.demand import DriveDemand

        self.torch, self.DriveDemand = torch, DriveDemand
        self.sim, self.plan = sim, plan
        plant = sim.plant
        names = list(sim.desc.joints)
        self.arm_idx = torch.tensor([names.index(n) for n in ARM_JOINTS], device=plant.cfg.device)
        self.hand_idx = torch.tensor([names.index(n) for n in HAND_JOINTS], device=plant.cfg.device)
        self.home = home_q.clone()  # [1, J]
        self.offset = torch.zeros(len(ARM_JOINTS), device=plant.cfg.device, dtype=home_q.dtype)
        self.stiffness = plant.drive_stiffness.expand(1, -1)
        self.damping = plant.drive_damping.expand(1, -1)
        self.prop_height_m, self.table_top_m = prop_height_m, table_top_m
        self.pelvis_w = pelvis_w
        sensor = sim.backend.scene[CONTACT_SENSOR]
        self.sensor = sensor
        self.bodies = list(sensor.sensor_names)
        self.trace: dict[str, list] = {k: [] for k in ("t_s", "phase", "prop_pos_w", "prop_quat_xyzw", "prop_vel_w",
                                                        "contact_n", "arm_error_rad", "arm_offset_rad")}

    def control(self) -> None:
        """Submit the demand for the tick starting now, and log the state."""
        torch = self.torch
        sim = self.sim
        t_s = sim.t_ns / 1e9
        arm, hand, phase = self.plan.at(t_s)
        q, _ = sim.joint_state()
        arm_t = torch.as_tensor(arm, device=q.device, dtype=q.dtype)
        err = arm_t - q[0, self.arm_idx]
        self.offset = torch.clamp(self.offset + INTEGRAL_GAIN * err, -INTEGRAL_LIMIT_RAD, INTEGRAL_LIMIT_RAD)
        target = self.home.clone()
        target[0, self.arm_idx] = arm_t + self.offset
        target[0, self.hand_idx] = torch.as_tensor(hand, device=q.device, dtype=q.dtype)
        plant = sim.plant
        drive, _, _ = plant.map.drive_state(target, torch.zeros_like(target))
        plant.submit(self.DriveDemand.pd(drive, self.stiffness, self.damping),
                     torch.full((1,), sim.t_ns, dtype=torch.long, device=drive.device))
        state = sim.backend.objects.state()
        force = self.sensor.data.force_matrix_w.torch[0, :, 0, :]  # [bodies, 3] on each body from the prop
        tr = self.trace
        tr["t_s"].append(t_s)
        tr["phase"].append(phase)
        tr["prop_pos_w"].append(state.free_position_m[0, 0].double().cpu().numpy())
        tr["prop_quat_xyzw"].append(state.free_quat_xyzw[0, 0].double().cpu().numpy())
        tr["prop_vel_w"].append(state.free_velocity_m_s[0, 0].double().cpu().numpy())
        tr["contact_n"].append(force.norm(dim=-1).double().cpu().numpy())
        tr["arm_error_rad"].append(err.double().cpu().numpy())
        tr["arm_offset_rad"].append(self.offset.double().cpu().numpy())

    def result(self) -> dict:
        tr = {k: (np.asarray(v) if k != "phase" else v) for k, v in self.trace.items()}
        t, pos, quat = tr["t_s"], tr["prop_pos_w"], tr["prop_quat_xyzw"]
        phases = tr["phase"]
        rest_k = max(i for i, p in enumerate(phases) if p == "settle")
        z_rest = float(pos[rest_k, 2])
        last = t >= t[-1] - 0.5  # the last half second of the hold
        contact = tr["contact_n"][last].mean(axis=0)
        touching = {b: round(float(f), 3) for b, f in zip(self.bodies, contact) if f > CONTACT_N}
        thumb = any("thumb" in b for b in touching)
        finger = any(("index" in b or "middle" in b) for b in touching)
        palm = any(("palm" in b or "wrist" in b) for b in touching)
        x, y, z, w = quat[-1]
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y)))))
        base_above = float(pos[-1, 2] - self.prop_height_m / 2 - self.table_top_m)
        hold = np.array([p == "hold" for p in phases])
        held_above = float((pos[hold, 2] - self.prop_height_m / 2 - self.table_top_m).min())
        close = np.array([p in ("descend", "close") for p in phases])
        tipped = float(max(math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (qq[0] ** 2 + qq[1] ** 2)))))
                           for qq in quat[close]))
        arm_err = np.abs(tr["arm_error_rad"][np.array([p in ("descend", "lift", "hold") for p in phases])])
        return {
            "success": bool(base_above >= LIFT_SUCCESS_M and thumb and finger),
            "lift_m": round(float(pos[-1, 2]) - z_rest, 4),
            "base_above_table_m": round(base_above, 4),
            "min_base_above_table_in_hold_m": round(held_above, 4),
            "contacts_end_n": touching, "thumb_contact": thumb, "finger_contact": finger, "palm_contact": palm,
            "prop_start_w": [round(float(v), 4) for v in pos[0]],
            "prop_rest_w": [round(float(v), 4) for v in pos[rest_k]],
            "prop_final_w": [round(float(v), 4) for v in pos[-1]],
            "prop_final_quat_xyzw": [round(float(v), 5) for v in quat[-1]],
            "prop_final_tilt_deg": round(tilt, 2),
            "prop_max_tilt_before_lift_deg": round(tipped, 2),
            "arm_tracking_max_rad": round(float(arm_err.max()), 4),
            "pelvis_w": [round(float(v), 4) for v in self.pelvis_w],
            "t_end_s": round(float(t[-1]), 3),
        }

    def save_trace(self, path: Path) -> None:
        tr = self.trace
        np.savez_compressed(path, **{k: np.asarray(v) for k, v in tr.items() if k != "phase"},
                            phase=np.asarray(tr["phase"]), bodies=np.asarray(self.bodies))


def build(args, scene: dict):
    """The simulation for one pick: a sensor session with its cameras (``--render``, Kit) or the same physics
    without Kit. Returns (sim, session or None, usd, home pose [J], base height)."""
    import torch

    from humanoid_sim.model.asset import asset_dir, load_profile
    from humanoid_sim.model.description import Description
    from humanoid_sim.model.poses import STANDING_CLEARANCE_M, initial_pose

    desc = Description.load(ROBOT)
    out = asset_dir(desc, load_profile(ROBOT), Path(args.assets))
    usd = out / json.loads((out / "asset.json").read_text())["usd"]
    home, height = initial_pose(usd, ROBOT, "home")
    base_z = height + STANDING_CLEARANCE_M
    entities = {CONTACT_SENSOR: contact_sensor()}
    if args.render:
        entities.update(observer_cameras(usd, base_z, depth=args.layers is not None))
    from humanoid_sim.world.room import Room

    room = Room.load(scene["room"], scene["spawn"], files=False)
    patch_sim_core(entities, room.spawn.yaw_rad)
    if args.render:
        from humanoid_sim.sensors.session import SensorSession, SessionCfg

        session = SensorSession(SessionCfg(robot=ROBOT, sensors=args.rig, room=scene["room"], spawn=scene["spawn"],
                                           objects=scene["objects"], lidar=False, device=args.device,
                                           assets=args.assets, images=None))
        if session.room is not None and session.room.splat is not None and session.room.boxes is None:
            # The splat has the floor: hide the flat ground from the cameras, as a session does for a room with boxes.
            import isaaclab.sim as sim_utils

            from humanoid_sim.sensors import rtx
            from humanoid_sim.sensors.session import GROUND_PRIM

            rtx.hide_from_cameras(sim_utils.get_current_stage(), GROUND_PRIM)
        return session.sim, session, usd, home, base_z
    import humanoid_sim.sim as sim_module
    from humanoid_sim.devices.demand import DriveDemand
    from humanoid_sim.world.objects import WorldObjects

    sim = sim_module.SimCore(usd, device=args.device, robot=ROBOT, fixed_base=True, base_height_m=base_z,
                             scene=room.boxes, collision=room.hulls, objects=WorldObjects.load(scene["objects"]),
                             render_each_step=False)
    # As the sensor session starts: the home pose, held at the baseline gains.
    plant = sim.plant
    q = home.to(device=plant.cfg.device, dtype=sim.joint_state()[0].dtype).unsqueeze(0)
    sim.write_joint_state(q, torch.zeros_like(q))
    hold, _, _ = plant.map.drive_state(q, torch.zeros_like(q))
    plant.submit(DriveDemand.pd(hold, plant.drive_stiffness.expand(1, -1), plant.drive_damping.expand(1, -1)),
                 torch.zeros(1, dtype=torch.long, device=hold.device))
    return sim, None, usd, home, base_z


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scene", required=True, help="the station manifest (build_station.py)")
    p.add_argument("--out", required=True)
    p.add_argument("--render", action="store_true", help="Kit: render the head cameras and observers")
    p.add_argument("--layers", choices=("rest", "held"), default=None,
                   help="with Kit: instead of the video, the observers' images before the reach or at the end of the "
                        "hold, of everything, of the splat, of the robot and prop and of the prop alone (layers/*.npz)")
    p.add_argument("--rig", default="g1-cameras-d435", help="the extra rig with the head cameras (rigs.EXTRAS)")
    p.add_argument("--fps", type=float, default=15.0, help="frames per second rendered with --render")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--assets", default=str(REPO / "outputs" / "assets"))
    p.add_argument("--grip", default=None, help="JSON of Grip fields to override (pick_plan.py)")
    args = p.parse_args()
    args.render |= args.layers is not None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scene = load_scene(Path(args.scene))
    if scene.get("observers"):  # a room's own: these two may stand behind its wall
        OBSERVERS.clear()
        OBSERVERS.update(scene["observers"])
    wall0 = time.perf_counter()

    kit = None
    if args.render:
        from humanoid_sim.sensors.rtx import start_kit

        kit = start_kit(args.device)

    sim, session, usd, home, base_z = build(args, scene)
    try:
        wall_built = time.perf_counter()
        if sim.period_ns != PERIOD_NS:
            raise RuntimeError(f"physics period {sim.period_ns} ns, expected {PERIOD_NS}")
        from kinematics import Urdf

        names = list(sim.desc.joints)
        home_d = {n: float(v) for n, v in zip(names, home.tolist())}
        root = sim.backend.robot.data.root_link_pose_w.torch[0].double().cpu().numpy()  # x y z, qx qy qz qw
        from humanoid_sim.sensors.geometry import quat_matrix

        R_pelvis = quat_matrix(root[3:])
        heading = scene["room_description"]["spawn"]["yaw_rad"]
        if abs(math.remainder(math.atan2(R_pelvis[1, 0], R_pelvis[0, 0]) - heading, 2 * math.pi)) > 1e-3:
            raise RuntimeError(f"the robot starts at {root.round(3).tolist()}, not turned by {heading:.3f} rad")
        prop = sim.backend.objects.state()
        centre_w = prop.free_position_m[0, 0].double().cpu().numpy()
        height = float(scene["prop"]["height_m"])
        base_pelvis = R_pelvis.T @ (centre_w - np.array([0, 0, height / 2]) - root[:3])
        grip = Grip(**{**scene.get("grip", {}), **(json.loads(args.grip) if args.grip else {})})
        timing = PickTiming()
        plan = plan_pick(Urdf(sim.desc.urdf_path), home_d, tuple(base_pelvis), grip=grip, timing=timing,
                         control_dt_s=CONTROL_NS / 1e9)
        q_home = home.to(device=sim.plant.cfg.device, dtype=sim.joint_state()[0].dtype).unsqueeze(0)
        pick = Pick(sim, plan, q_home, height, float(scene["table_top_m"]), root)
        every = CONTROL_NS // sim.period_ns
        render_ns = int(round(1e9 / args.fps)) if session is not None else 0
        next_render = 0
        frames = 0
        steps = int(round(timing.total * 1e9)) // sim.period_ns + 1
        physics_ms = []
        for k in range(steps):
            if k % every == 0:
                pick.control()
            if args.layers == "rest" and sim.t_ns == LAYERS_AT_NS:
                save_layers(session, out, "rest", render_ns)
            if session is not None and not args.layers and sim.t_ns >= next_render:
                save_frames(session, out, frames, render_ns)
                frames += 1
                next_render += render_ns
            t = time.perf_counter()
            sim.step()
            physics_ms.append(1e3 * (time.perf_counter() - t))
        pick.control()  # the state at the end
        if args.layers == "held":
            save_layers(session, out, "held", render_ns)
        elif args.layers is None and session is not None:
            save_frames(session, out, frames, render_ns, still=True)
            frames += 1
        result = pick.result()
        result.update({
            "scene": {k: scene[k] for k in ("room", "spawn", "objects")},
            "scene_sha256": scene.get("sha256", {}),
            "physics": {"solver": sim.solver, "integrator": sim.integrator, "period_ns": sim.period_ns,
                        "overrides": PHYSICS, "fixed_base": True, "base_height_m": round(base_z, 4)},
            "control": {"period_ns": CONTROL_NS, "integral_gain": INTEGRAL_GAIN, "gains": "baseline drive gains"},
            "plan": {"grip": plan.grip.__dict__, "timing": plan.timing.__dict__,
                     "ik_error_m": plan.ik_error_m, "ik_error_rad": plan.ik_error_rad,
                     "prop_base_pelvis_m": [round(float(v), 4) for v in base_pelvis]},
            "render": None if session is None else {"rig": args.rig, "fps": args.fps, "frames": frames,
                                                    "observers": {k: [list(e), list(t)] for k, (e, t)
                                                                  in OBSERVERS.items()}},
            "wall_s": {"build": round(wall_built - wall0, 1), "pick": round(time.perf_counter() - wall_built, 1)},
            "physics_step_ms_median": round(float(np.median(physics_ms)), 3),
            "contact_sensor_bodies": pick.bodies,
        })
        pick.save_trace(out / "trace.npz")
        (out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps({k: result[k] for k in ("success", "lift_m", "base_above_table_m", "contacts_end_n",
                                                 "prop_final_w", "prop_final_tilt_deg", "wall_s")}))
    except Exception:
        if kit is None:
            raise
        # Closing Kit ends the process with status 0 and takes the traceback with it.
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    finally:
        if session is not None:
            session.close()
        else:
            sim.close()
        if kit is not None:
            kit.close()


def save_layers(session, out: Path, tag: str, dt_ns: int, renders: int = 12) -> None:
    """The observers' views now, each rendered with parts of the stage hidden: ``full``, ``splat`` (the splat alone),
    ``mesh`` (the robot and the prop) and ``prop`` (the prop alone); the depth to the image plane of the last two; the
    camera's matrix and its pose (OpenCV axes, world frame). Once per process: Kit does not draw a splat again that was
    hidden, so it is hidden last."""
    import isaaclab.sim as sim_utils
    from pxr import UsdGeom

    from humanoid_sim.sensors.geometry import quat_matrix
    from humanoid_sim.sensors.rtx import SPLAT_PRIM

    env = "/World/envs/env_0"
    stage = sim_utils.get_current_stage()
    parts = {"splat": SPLAT_PRIM, "robot": f"{env}/Robot", "prop": f"{env}/Objects/free_0000"}
    for path in parts.values():
        if not stage.GetPrimAtPath(path).IsValid():
            raise RuntimeError(f"no prim at {path}")
    sim = session.sim
    data = {name: {} for name in OBSERVERS}
    for layer, shown in (("full", ("splat", "robot", "prop")), ("splat", ("splat",)), ("mesh", ("robot", "prop")),
                         ("prop", ("prop",))):
        for part, path in parts.items():
            UsdGeom.Imageable(stage.GetPrimAtPath(path)).GetVisibilityAttr().Set(
                UsdGeom.Tokens.inherited if part in shown else UsdGeom.Tokens.invisible)
        for _ in range(renders):  # the denoiser's history forgets the hidden parts
            session.render_at(sim.t_ns, dt_ns)
        for name in OBSERVERS:
            camera = sim.backend.scene[name]
            camera.update(dt_ns / 1e9, force_recompute=True)
            data[name][f"rgb_{layer}"] = camera.data.output["rgb"][0, ..., :3].cpu().numpy()
            if layer in ("mesh", "prop"):
                data[name][f"depth_{layer}"] = camera.data.output["distance_to_image_plane"][0, ..., 0].cpu().numpy()
    (out / "layers").mkdir(exist_ok=True)
    for name in OBSERVERS:
        camera = sim.backend.scene[name]
        T = np.eye(4)
        T[:3, :3] = quat_matrix(camera.data.quat_w_ros.torch[0].double().cpu().numpy())
        T[:3, 3] = camera.data.pos_w.torch[0].double().cpu().numpy()
        np.savez_compressed(out / "layers" / f"{tag}_{name}.npz", **data[name], T_world_camera=T,
                            K=camera.data.intrinsic_matrices.torch[0].double().cpu().numpy())


def save_frames(session, out: Path, index: int, dt_ns: int, *, still: bool = False) -> None:
    """Render now and write every shown stream's frame (JPEG) and, with ``still``, a PNG of each."""
    from PIL import Image

    sim = session.sim
    session.render_at(sim.t_ns, dt_ns)
    images = {f"{cam}_{stream}": session.last_images[(cam, stream)] for cam, stream in STILL_STREAMS
              if (cam, stream) in session.last_images}
    for name in OBSERVERS:
        camera = sim.backend.scene[name]
        camera.update(dt_ns / 1e9)
        images[name] = camera.data.output["rgb"][0, ..., :3].cpu().numpy()
    for name, image in images.items():
        d = out / "frames" / name
        d.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.ascontiguousarray(image)).save(d / f"{index:05d}.jpg", quality=90)
        if still:
            Image.fromarray(np.ascontiguousarray(image)).save(out / f"still_{name}.png")


if __name__ == "__main__":
    main()
