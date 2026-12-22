"""Demonstrations for a G1 VLA (Isaac-GR00T unitree_g1_sonic) at the filmed hangar table: SONIC (Controls' Python
runtime, onnxruntime on the CPU) tracks scripted whole-body references on Controls' MuJoCo G1 (ethrc_sim UnitreePlant)
at a 5 ms physics period, its Dex3 hands driven at the robot's hand gains, the table, the wall and the task's objects as
rigid bodies. Tasks: "pick" (the thermos into the basket, right hand), "push_basket" (the empty basket pushed to the
left, right palm) and "lift" (the thermos lifted and set down again where it stood, right hand; no basket).

Everything is in the robot frame here: the pelvis starts over the origin facing +x. Each episode draws the robot's place
at the table (the "stance": its offset and heading), the objects' places, the thermos' mass and friction and the hand's
grip, and writes for render.py and convert.py:
  ep_NNNNN.npz   per 20 ms tick: joint states and targets, SONIC's token (the action), the pelvis and IMU, every
                 robot body's pose and the objects' poses (MuJoCo world = robot frame)
  ep_NNNNN.json  the draw, the room-from-robot transform, the prompt, success and why

    python vla/gen_mj.py --task pick --episodes 20 --seed 0 --out OUT
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROBOT = "g1_29dof_with_hand_rev_1_0"
HZ = 50
DT = 0.005  # physics period (s), as for every solver
SIDES = ("left", "right")
HANDS = {s: tuple(f"{s}_hand_{f}_joint" for f in ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1",
                                                   "middle_0", "middle_1")) for s in SIDES}
HAND_KP, HAND_KD, HAND_TAU = 1.5, 0.2, 2.0  # unitree-hands.yaml's gains; Dex3-1 motors' torque (modeled)
PROMPTS = {"pick": ["put the blue bottle in the orange basket", "place the blue bottle into the basket",
                    "pick up the blue bottle and put it in the basket"],
           "push_basket": ["push the basket to the left", "slide the orange basket to the left",
                           "move the empty basket to the left"],
           "lift": ["pick up the blue bottle and put it back down", "lift the blue bottle and set it down again",
                    "lift the blue bottle up and put it back on the table"]}
# The ZED (camera.py, the head pitched as set on the robot) must stay clear of the thermos and the hands: an episode that
# brings either closer is refused, whatever its outcome.
HEAD_DEG = 0.0  # the head on its measured seat (render.py --head-deg)
STAND_BASE_H = 0.764  # SONIC's standing pelvis height (m), for the plan check of a drawn scene
CLEAR_THERMOS_M, CLEAR_HAND_M = 0.20, 0.15
# A clean pick: the thermos moves at most 3 cm before the lift (the 12-11 batch: 35 of 39 under 2.2 cm, four 3.8-5.2 cm)
# and tilts at most 25 degrees in the hand.
SHOVE_MAX_M, TILT_HELD_MAX_DEG = 0.03, 25.0
# what the right hand may touch in each task (gen_mj's clean-contact filter)
TOUCH_OK = {"pick": "thermos", "push_basket": "basket", "lift": "thermos"}
# a lift is kept when the thermos' foot rose this far (and the plan's lift less 4 cm)
LIFT_MIN_M = 0.06
STAND_UP_GAIN = 0.5  # of the held thermos' lean taken out at each closed-loop step (every 10 ticks)
STAND_UP_MAX_DEG = 25.0


def _rotvec(v) -> np.ndarray:
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(v) / th
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def _rot_axis_angle(R: np.ndarray):
    th = math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v / max(np.linalg.norm(v), 1e-12), th


def _tilt_deg(q) -> float:
    w, x, y, z = q
    return math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y)))))


def quat_wxyz(R: np.ndarray) -> np.ndarray:
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=np.float64).reshape(9))
    return q


def yaw_R(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Scene:
    """The table, the wall and the objects of assets/scene.json, placed in the robot frame for one episode."""

    def __init__(self, assets: Path):
        self.cfg = json.loads((assets / "scene.json").read_text())
        self.pieces = {n: np.load(assets / f"{n}_collision.npz") for n in self.cfg["objects"]}

    def build(self, spec, room_from_robot: np.ndarray, placed: dict, physics: dict) -> None:
        """Adds the static table and wall (room frame -> robot frame) and the free objects at ``placed``
        (name -> 4x4 pose in the robot frame) to the MjSpec."""
        import mujoco

        robot_from_room = np.linalg.inv(room_from_robot)
        w = spec.worldbody
        kw = dict(friction=[0.7, 0.01, 0.001], condim=4)
        t = self.cfg["table"]
        c = robot_from_room @ np.r_[t["center_xy_m"], t["top_m"] - 0.02, 1.0]
        yaw = math.atan2(robot_from_room[1, 0], robot_from_room[0, 0]) + t.get("yaw_rad", 0.0)
        g = w.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[*t["half_xy_m"], 0.02], pos=c[:3].tolist(), **kw)
        g.quat = quat_wxyz(yaw_R(yaw)).tolist()
        for sx in (-1, 1):
            for sy in (-1, 1):
                leg = robot_from_room @ np.r_[t["center_xy_m"][0] + sx * (t["half_xy_m"][0] - 0.03),
                                             t["center_xy_m"][1] + sy * (t["half_xy_m"][1] - 0.03), t["top_m"] / 2 - 0.02, 1.0]
                w.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02, 0.02, t["top_m"] / 2 - 0.02], pos=leg[:3].tolist(), **kw)
        wl = self.cfg["wall"]
        n = np.array(wl["normal_xy"] + [0.0])
        p = robot_from_room @ np.r_[n[:2] * (wl["offset_m"] + 0.05), 1.5, 1.0]
        g = w.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 4.0, 1.5], pos=p[:3].tolist(), **kw)
        g.quat = quat_wxyz(yaw_R(math.atan2(robot_from_room[1, 0], robot_from_room[0, 0]) + math.atan2(n[1], n[0]))).tolist()
        for name, T in placed.items():
            o = self.cfg["objects"][name]
            b = w.add_body(name=name, pos=T[:3, 3].tolist(), quat=quat_wxyz(T[:3, :3]).tolist())
            b.add_freejoint()
            f = self.pieces[name]
            pts = np.split(f["points"], np.cumsum(f["counts"])[:-1])
            vol = np.array([max(np.prod(np.ptp(q, 0)), 1e-9) for q in pts])
            mass = physics.get(f"{name}_mass", o["mass_kg"])
            mu = physics.get(f"{name}_friction", o["friction"])
            for i, q in enumerate(pts):
                m = spec.add_mesh(name=f"{name}_{i}")
                m.uservert = np.asarray(q, float).ravel().tolist()
                b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}_{i}", mass=float(mass * vol[i] / vol.sum()),
                           friction=[mu, 0.01, 0.001], condim=4)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--task", choices=("pick", "push_basket", "lift"), default="pick")
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--assets", default=str(HERE / "assets"))
    p.add_argument("--controls", default=os.path.expanduser("~/controls/ros2_ws/src"))
    p.add_argument("--bundle", default=os.path.expanduser("~/sonic/gear-sonic-v1.1"))
    p.add_argument("--desc", default=os.path.expanduser(f"~/humanoid-urdf/{ROBOT}"))
    p.add_argument("--video", type=int, default=0, help="episodes that also get a MuJoCo review video")
    p.add_argument("--contact", choices=("pyramidal", "elliptic"), default="elliptic",
                   help="MuJoCo's friction cone; elliptic with a high impratio keeps a grasp from creeping out of the hand")
    p.add_argument("--impratio", type=float, default=10.0)
    p.add_argument("--plan-opts", default="{}", help="JSON overrides of plan.py's PICK knobs")
    p.add_argument("--walk", action="store_true", help="start 0.6-1.0 m back from the stance and walk up to it first "
                   "(SONIC's planner, velocity commands), then do the task")
    p.add_argument("--start", choices=("defaults", "planner"), default="defaults",
                   help="defaults: SONIC holds its default pose 1.5 s before the task; planner: as the robot starts, SONIC's "
                        "planner idle stand for --idle-seconds, then serve.py's entry tokens (assets/entry_tokens.npy)")
    p.add_argument("--idle-seconds", type=float, default=4.0)
    p.add_argument("--near-tape", type=float, default=0.0,
                   help="this share of the episodes placed about the robot test's tape marks (ood.py at_tape, scattered "
                        "twice as wide as by eye) instead of the task's wide draw")
    p.add_argument("--stance-x", type=float, nargs=2, help="the stance's offset toward the table, drawn in [LO, HI] m "
                   "(scene.json's stance x_m otherwise): -0.06 0 stands 0.40-0.46 m from the edge, the far half")
    args = p.parse_args()
    entry_raw = np.load(Path(args.assets) / "entry_tokens.npy").astype(np.float32)  # serve.py's entry, for --start planner
    entry_pad = np.concatenate([entry_raw, np.repeat(entry_raw[-1:], 60, 0)])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    src, desc_dir = Path(args.controls), Path(args.desc)
    sys.path[:0] = [str(src / "body/ethrc_policy_core"), *(str(c) for c in sorted((src / "contracts").iterdir())), str(src / "sim/ethrc_sim"),
                    str(HERE), str(HERE.parent / "real2sim/sim")]
    actuators = desc_dir / "actuators.yaml"
    os.environ.setdefault("ETHRC_ACTUATORS_YAML", str(actuators))
    os.environ.setdefault("ETHRC_ROBOT_DESCRIPTION", f"{ROBOT}_description")

    import mujoco
    import onnxruntime as ort

    # One thread per SONIC session: episodes run side by side, one per core.
    _session = ort.InferenceSession

    def one_thread_session(path, sess_options=None, providers=None, **kw):
        so = sess_options or ort.SessionOptions()
        so.intra_op_num_threads = so.inter_op_num_threads = 1
        return _session(path, sess_options=so, providers=providers, **kw)

    ort.InferenceSession = one_thread_session
    import ethrc_sim.unitree_plant as up
    from ethrc_policy_core.robot_state import RobotState
    from ethrc_policy_core.sonic import motion as motions
    from ethrc_policy_core.sonic.runtime import LatentInput, PlannerInput, Reference, SonicRuntime, Source, VelocityInput
    from kinematics import Urdf
    from camera import thermos_axis, torso_to_camera
    from plan import ARM_JOINTS, plan_episode, quintic
    from scene import draw_scene

    urdf_path = desc_dir / f"{ROBOT}_description" / f"{ROBOT}.urdf"
    mjcf = desc_dir / f"{ROBOT}_description" / f"{ROBOT}.xml"
    runtime = SonicRuntime(Path(args.bundle), actuators=str(actuators), providers=["CPUExecutionProvider"])
    bj = {j.name: j for j in runtime.bundle.joints}
    names = runtime.joint_names
    kp = np.array([bj[n].stiffness_nm_per_rad for n in names])
    kd = np.array([bj[n].damping_nm_s_per_rad for n in names])
    defaults = {n: bj[n].default_position_rad for n in names}
    robot_mode = next(k for k in ("joints", "robot_joints") if k in runtime._mode_ids)
    urdf = Urdf(urdf_path)
    scene = Scene(Path(args.assets))
    cfg = scene.cfg
    if args.stance_x:
        cfg["stance"]["x_m"] = list(args.stance_x)
    rng = np.random.default_rng(args.seed)
    plan_opts = json.loads(args.plan_opts)
    T_tc = torso_to_camera(Path(args.assets) / "g1.urdf", math.radians(HEAD_DEG))  # the camera mount, as render.py has it
    stand = np.eye(4)
    stand[2, 3] = STAND_BASE_H

    def feasible(rfr: np.ndarray, poses: dict) -> bool:
        """The scripted arm's plan for a drawn scene from a standing pelvis, before any physics (the plan from the
        settled pelvis below decides the episode)."""
        objs = {n: np.linalg.inv(rfr @ stand) @ T for n, T in poses.items()}
        return plan_episode(args.task, urdf, dict(defaults), objs, cfg, np.random.default_rng(int(rng.integers(2**31))),
                            list(names), {**plan_opts, "check": True}).ok

    def make_plant(room_from_robot, placed, physics):
        original = up.add_environment

        def add_env(spec, environment):
            original(spec, environment)
            # The Dex3 fingers as humanoid-sim drives them (profile model.unitree_hands: armature 1e-3, friction 0.04);
            # the hand's damping gain is the joint's own damping, integrated implicitly: an explicit 0.2 N m s/rad on
            # a near-massless finger at 5 ms diverges.
            for s in SIDES:
                for j in HANDS[s]:
                    jt = spec.joint(j)
                    jt.armature = 1e-3
                    jt.damping = [HAND_KD, 0.0, 0.0]
                    jt.frictionloss = 0.04
            scene.build(spec, room_from_robot, placed, physics)

        up.add_environment = add_env
        try:
            plant = up.UnitreePlant(mjcf, actuators, up.ImuNames("imu_in_pelvis", "imu-pelvis-angular-velocity",
                                                                 "imu-pelvis-linear-acceleration"),
                                    "free", timestep=DT, environment="empty")
        finally:
            up.add_environment = original
        return plant

    summary = []
    for ep in range(args.episodes):
        t_wall = time.time()
        # ---- the draw: where the robot stands at the table, where the objects are, how they feel ----
        task = cfg["tasks"][args.task]
        if args.near_tape > 0 and rng.random() < args.near_tape:
            import ood
            yaw, room_from_robot, drawn, poses = ood.place_scene(cfg, ood.CONDITIONS["at_tape"]["place"], rng,
                                                                 eye_scale=dict(robot_m=0.04, robot_deg=6.0, thing_m=0.04))
            off, n_draws = np.zeros(2), 1
            for n in [n for n in drawn if n not in task["objects"]]:  # the lift has no basket
                drawn.pop(n)
                poses.pop(n)
        else:
            yaw, off, room_from_robot, drawn, poses, n_draws = draw_scene(cfg, args.task, rng,
                                                                          None if args.walk else feasible, args.walk)
        robot_from_room = np.linalg.inv(room_from_robot)
        placed = {n: robot_from_room @ T for n, T in poses.items()}
        draw = {"stance_offset_m": off.round(4).tolist(), "stance_yaw_deg": round(math.degrees(yaw), 2), "scene_draws": n_draws}
        for name, (xy, a) in drawn.items():
            draw[name] = {"xy_m": xy.round(4).tolist(), "yaw_rad": round(a, 4)}
        physics = {f"{n}_mass": float(rng.uniform(*cfg["objects"][n]["mass_range_kg"])) for n in placed}
        physics.update({f"{n}_friction": float(rng.uniform(*cfg["objects"][n]["friction_range"])) for n in placed})
        draw["physics"] = {k: round(v, 3) for k, v in physics.items()}
        plant = make_plant(room_from_robot, placed, physics)
        model, data = plant.model, plant.data
        if args.contact == "elliptic":
            model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        model.opt.impratio = args.impratio
        motors = {m.joint: m for m in plant.motors}
        hand_dof = {j: int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for s in SIDES
                    for j in HANDS[s]}
        hand_qpos = {j: int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for s in SIDES
                     for j in HANDS[s]}
        pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        hand_ids = [i for i in range(model.nbody) if "_hand_" in model.body(i).name or "wrist_yaw" in model.body(i).name]
        robot_bodies = [i for i in range(1, model.nbody) if model.body(i).name not in placed]
        obj_ids = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in placed}
        # clean contacts: the robot may touch the floor with its feet and the task's object with its right hand, and
        # nothing else (the table, its legs, the wall, the other object, itself); any penetration counts
        robot_set = set(robot_bodies)
        obj_by_body = {b: n for n, b in obj_ids.items()}
        touch_ok = TOUCH_OK[args.task]
        floor_geoms = {gi for gi in range(model.ngeom) if model.geom_type[gi] == mujoco.mjtGeom.mjGEOM_PLANE}
        touches = {}

        def touch_check(phase: str) -> None:
            for c in data.contact[:data.ncon]:
                if c.dist >= 0.0:
                    continue
                b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
                if b1 not in robot_set:
                    b1, b2 = b2, b1
                if b1 not in robot_set:
                    continue
                n1 = model.body(b1).name
                if b2 in robot_set:
                    n2 = model.body(b2).name
                    if "wrist" in n1 and "wrist" in n2 and n1.split("_")[0] == n2.split("_")[0]:
                        continue  # the wrist links' convex hulls overlap in every pose (not a real touch)
                    key = " x ".join(sorted((n1, n2)))
                elif b2 in obj_by_body:
                    if obj_by_body[b2] == touch_ok and (n1.startswith("right_hand_") or n1 == "right_wrist_yaw_link"):
                        continue
                    key = f"{n1} x {obj_by_body[b2]}"
                else:
                    floor = c.geom1 in floor_geoms or c.geom2 in floor_geoms
                    if floor and "ankle_roll" in n1:
                        continue
                    key = f"{n1} x {'floor' if floor else 'table/wall'}"
                if -c.dist > touches.get(key, (0.0, ""))[0]:
                    touches[key] = (float(-c.dist), phase)
        substeps = round(runtime.dt / DT)

        def state(t_ns):
            imu = plant.imu()
            return RobotState({n: float(data.qpos[motors[n].qpos]) for n in names},
                              {n: float(data.qvel[motors[n].dof]) for n in names},
                              tuple(float(v) for v in imu.quaternion), tuple(float(v) for v in imu.gyroscope), t_ns)

        def tick(target: dict, fingers: dict):
            tgt = np.array([target[n] for n in names])
            for _ in range(substeps):
                q = np.array([data.qpos[motors[n].qpos] for n in names])
                dq = np.array([data.qvel[motors[n].dof] for n in names])
                tau = kp * (tgt - q) - kd * dq
                req = [0.0] * len(plant.motors)
                for n, tq in zip(names, tau, strict=True):
                    req[motors[n].index] = motors[n].sign * float(tq)
                hand = {}
                for j, qt in fingers.items():
                    e = qt - data.qpos[hand_qpos[j]]
                    hand[hand_dof[j]] = float(np.clip(HAND_KP * e, -HAND_TAU, HAND_TAU))
                plant.step(req, hand)

        def inject(qref: dict, base_h: float):
            pos = np.stack([qref[n] for n in names], axis=1)
            pos = np.concatenate([pos, np.repeat(pos[-1:], 60, 0)])
            vel = np.gradient(pos, 1.0 / HZ, axis=0)
            n = len(pos)
            m = motions.Motion(pos, vel, np.tile([0.0, 0.0, base_h], (n, 1)), np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)),
                               name=f"scripted_{args.task}")
            with runtime._lock:
                runtime._source = Source.PLANNER
                runtime._seed = None
                runtime._pending = (m, 0)
                runtime._plan = motions.Motion.empty(len(names), "planner")
                runtime._motion = motions.Motion.empty(len(names))
                runtime._request_mode = "scripted"
                runtime._command_mode_id = runtime._mode_ids[robot_mode]
                # re-anchor as a new stream does: the reference's heading becomes the robot's present one (after a
                # walk it faces another way than at reset, and an unanchored reference would turn it back)
                runtime._reinitialize_heading = True

        # ---- SONIC's entry pose, set down on the floor; SONIC holds it still for 1.5 s (its start-up transient) ----
        mujoco.mj_resetData(model, data)
        plant.pose(defaults)
        for j in hand_qpos:
            data.qpos[hand_qpos[j]] = 0.0
        walk_start = None
        if args.walk:  # the robot starts back from its stance (the world here), turned a little
            back, side, turn = rng.uniform(0.6, 1.0), rng.uniform(-0.2, 0.2), math.radians(rng.uniform(-15.0, 15.0))
            data.qpos[0:2] = [-back, side]
            data.qpos[3:7] = [math.cos(turn / 2), 0.0, 0.0, math.sin(turn / 2)]
            walk_start = dict(back_m=round(back, 3), side_m=round(side, 3), turn_deg=round(math.degrees(turn), 1))
            draw["walk_start"] = walk_start
        plant.lift(0.0)
        mujoco.mj_forward(model, data)
        if os.environ.get("VLA_DEBUG"):
            hits = {(model.body(model.geom_bodyid[c.geom1]).name, model.body(model.geom_bodyid[c.geom2]).name)
                    for c in data.contact[:data.ncon]}
            print("contacts at the start", sorted(hits), flush=True)
            for b in ("right_hand_palm_link", "left_hand_palm_link", "right_wrist_yaw_link"):
                print(b, np.round(data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b)], 3), flush=True)
        t_ns = 0
        runtime.reset(state(t_ns))
        open_hands = {j: 0.0 for s in SIDES for j in HANDS[s]}
        rec_walk = []  # (record entry) ticks before the task: the walk up, kept in the episode
        if walk_start is not None:
            every = round(runtime.bundle.control_frequency_hz / runtime.bundle.planner.planner_frequency_hz)
            seq, arrived, k = 0, 0, 0
            body = defaults
            while k < int(16 * HZ):
                # the pelvis' place and heading against the stance (the origin, facing +x)
                yaw_now = math.atan2(data.xmat[pelvis][3], data.xmat[pelvis][0])
                d = -data.xpos[pelvis][:2]
                c, s_ = math.cos(yaw_now), math.sin(yaw_now)
                fwd, lat = c * d[0] + s_ * d[1], -s_ * d[0] + c * d[1]
                if k < int(0.8 * HZ) or arrived:
                    cmd = PlannerInput("idle", 0.0)
                else:
                    # SONIC's planner stands still below a walking speed: stop within 7 cm and 6 deg of the stance (the
                    # plan is made from where the pelvis ends up), and never ask for less than a step's speed before that
                    if fwd < 0.03 and abs(lat) < 0.06 and abs(yaw_now) < math.radians(5):
                        arrived = k
                        cmd = PlannerInput("idle", 0.0)
                    else:
                        vx = float(np.clip(1.2 * fwd, -0.1, 0.45))
                        vy = float(np.clip(1.2 * lat, -0.2, 0.2))
                        speed = math.hypot(vx, vy)
                        if 0 < speed < 0.15:
                            vx, vy = vx * 0.15 / speed, vy * 0.15 / speed
                        cmd = VelocityInput(vx, vy, float(np.clip(-1.5 * yaw_now, -0.5, 0.5)))
                if os.environ.get("VLA_DEBUG") and k % 50 == 0:
                    print(f"walk t={k / HZ:4.1f} pelvis {np.round(data.xpos[pelvis], 3)} yaw {math.degrees(yaw_now):+.1f} "
                          f"fwd {fwd:+.3f} lat {lat:+.3f} cmd {cmd}", flush=True)
                seq += 1
                runtime.set_reference(Reference(seq, 10**18, cmd))
                if k % every == 0:
                    runtime.planner_tick()
                stt = state(t_ns)
                tg = runtime.step(stt, t_ns)
                body = tg or body
                rec_walk.append((stt, dict(body), runtime._token.copy(),
                                 np.c_[data.xpos[robot_bodies], data.xquat[robot_bodies]].copy(),
                                 [np.r_[data.xpos[obj_ids[n]], data.xquat[obj_ids[n]]] for n in placed],
                                 data.xquat[pelvis].copy(), data.xpos[pelvis].copy()))
                tick(body, open_hands)
                t_ns += int(1e9 / HZ)
                k += 1
                if arrived and k - arrived > int(1.0 * HZ):
                    break
            draw["walk_ticks"] = len(rec_walk)
            draw["walk_arrived"] = bool(arrived)
            draw["walk_end_err_m"] = np.round(data.xpos[pelvis][:2], 3).tolist()
            if not arrived:
                print("EP", ep, "did not arrive", flush=True)
                continue
        zs = []
        if args.start == "planner":  # as on the robot: SONIC's planner idle stand, then serve.py's entry (hands open)
            every = round(runtime.bundle.control_frequency_hz / runtime.bundle.planner.planner_frequency_hz)
            n_idle, body = int(args.idle_seconds * HZ), defaults
            for k in range(n_idle + len(entry_raw)):
                if k < n_idle:
                    runtime.set_reference(Reference(k + 1, 10**18, PlannerInput("idle", 0.0)))
                    if k % every == 0:
                        runtime.planner_tick()
                elif k == n_idle:
                    runtime.set_reference(Reference(k + 1, 10**18, LatentInput(round(t_ns * HZ / 1e9), "sonic.nvidia.com/v1.1",
                                                                              entry_pad)))
                tg = runtime.step(state(t_ns), t_ns)
                body = tg or body
                tick(body, open_hands)
                t_ns += int(1e9 / HZ)
                if k >= n_idle + len(entry_raw) - 30:  # the entry's last 0.6 s: it holds SONIC's defaults
                    zs.append(float(data.xpos[pelvis][2]))
            draw["start"] = "planner"
        else:
            inject({n: np.full(75, defaults[n]) for n in names}, 0.75)
            for k in range(75):
                tg = runtime.step(state(t_ns), t_ns)
                tick(tg or defaults, open_hands)
                t_ns += int(1e9 / HZ)
                if k >= 40:
                    zs.append(float(data.xpos[pelvis][2]))
        base_h = float(np.mean(zs))
        # ---- the plan, in the pelvis frame (the robot frame lifted by the working pelvis height) ----
        pelvis_T = np.eye(4)
        pelvis_T[:3, :3] = data.xmat[pelvis].reshape(3, 3)
        pelvis_T[:3, 3] = data.xpos[pelvis]
        objs_pelvis = {n: np.linalg.inv(pelvis_T) @ placed[n] for n in placed}
        T_top = np.eye(4)  # the table's top, for the plan's clearance of the reach and the way home
        T_top[:2, 3], T_top[2, 3] = cfg["table"]["center_xy_m"], cfg["table"]["top_m"]
        objs_pelvis["table"] = np.linalg.inv(pelvis_T) @ robot_from_room @ T_top
        if os.environ.get("VLA_DEBUG"):
            R = data.xmat[pelvis].reshape(3, 3)
            print("settled: yaw", round(math.degrees(math.atan2(data.xmat[pelvis][3], data.xmat[pelvis][0])), 1), "pelvis", np.round(data.xpos[pelvis], 3), "tilt deg", round(math.degrees(math.acos(min(1.0, R[2, 2]))), 1),
                  {n: np.round(v[:3, 3], 3).tolist() for n, v in objs_pelvis.items()}, flush=True)
        plan = plan_episode(args.task, urdf, dict(defaults), objs_pelvis, cfg, rng, list(names), plan_opts)
        if not plan.ok:
            print("EP", ep, "no plan:", plan.why, flush=True)
            continue
        inject(plan.body, base_h)
        P0 = pelvis_T.copy()
        tags = plan.info["tags"]
        # closed loop: re-solve the arm from the measured pelvis every 10 ticks while the hand goes down to the grip
        # (until it closes), while it lowers the thermos and while it pushes, then play the rest from there
        CLOSE_LOOP = {"descend": len(tags), "lower": len(tags), "sweep": len(tags), "push": len(tags)}
        # the lift sets the thermos down until its foot meets the table, then the arm stays where it was (SONIC's lag, 5
        # ticks, back) while the hand opens, and fades back to the plan over the retreat: SONIC's tracking error would
        # otherwise press a thermos that slid in the hand into the table, and tip it over when let go
        touchdown = None
        # and while it holds and lowers it, the hand turns about the grip so the thermos stands straight (SONIC's wrist
        # and the grip let it lean 5-15 deg ahead; leaning over 11 deg when set down, it tipped over as the hand let go)
        stand_up = np.eye(3)
        if args.task == "lift":
            CLOSE_LOOP["hold"] = len(tags)

        def thermos_down() -> bool:
            i = obj_ids["thermos"]
            for c in data.contact[:data.ncon]:
                b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
                if i in (b1, b2):
                    o = b2 if b1 == i else b1
                    if o not in robot_set and o not in obj_by_body and c.dist < 0.002:
                        return True
            return False
        rec = {k: [] for k in ("t", "q_body", "dq_body", "q_hand_left", "q_hand_right", "target_body",
                               "target_hand_left", "target_hand_right", "token", "base_quat_wxyz", "base_pos",
                               "ang_vel_b", "init_base_quat", "init_ref_quat", "ref_body", "objects", "bodies")}
        T = len(plan.t) + 25
        tilt_max, z_min = 0.0, 9.0
        clear = {"thermos": 9.0, "hand": 9.0}

        def camera_clearance():
            Tt = np.eye(4)
            Tt[:3, :3] = data.xmat[torso_id].reshape(3, 3)
            Tt[:3, 3] = data.xpos[torso_id]
            cam = (Tt @ T_tc)[:3, 3]
            clear["hand"] = min(clear["hand"], float(np.min(np.linalg.norm(data.xpos[hand_ids] - cam, axis=1))))
            if "thermos" in obj_ids:
                i = obj_ids["thermos"]
                pts = thermos_axis(np.r_[data.xpos[i], data.xquat[i]], cfg["objects"]["thermos"]["height_m"])
                clear["thermos"] = min(clear["thermos"], float(np.min(np.linalg.norm(pts - cam, axis=1))))
        for stt, body_w, tok, bodies_w, objs_w, quat_w, pos_w in rec_walk:  # the walk, recorded as the task's lead-in
            rec["t"].append(len(rec["t"]) / HZ)
            rec["q_body"].append([stt.positions[n] for n in names])
            rec["dq_body"].append([stt.velocities[n] for n in names])
            for s in SIDES:
                rec[f"q_hand_{s}"].append([0.0] * 7)
                rec[f"target_hand_{s}"].append([0.0] * 7)
            rec["target_body"].append([body_w[n] for n in names])
            rec["token"].append(tok)
            rec["base_quat_wxyz"].append(quat_w.tolist())
            rec["base_pos"].append(pos_w.tolist())
            rec["ang_vel_b"].append(list(stt.angular_velocity))
            rec["init_base_quat"].append(list(getattr(runtime, "_init_base_quat", (1.0, 0.0, 0.0, 0.0))))
            rec["init_ref_quat"].append(list(getattr(runtime, "_init_ref_quat", (1.0, 0.0, 0.0, 0.0))))
            rec["ref_body"].append([body_w[n] for n in names])
            rec["objects"].append(objs_w)
            rec["bodies"].append(bodies_w)
        viewer = None
        if ep < args.video:
            import imageio.v2 as imageio

            renderer = mujoco.Renderer(model, 360, 640)
            cam = mujoco.MjvCamera()
            mujoco.mjv_defaultFreeCamera(model, cam)
            yaw0 = math.atan2(P0[1, 0], P0[0, 0])  # behind the robot's right shoulder, at the hand (the wall is beyond)
            cam.lookat[:] = [*(P0[:2, 3] + np.array([[math.cos(yaw0), -math.sin(yaw0)], [math.sin(yaw0), math.cos(yaw0)]])
                               @ [0.45, -0.12]), 0.85]
            cam.distance, cam.azimuth, cam.elevation = 1.4, math.degrees(yaw0) + 70.0, -30.0
            viewer = imageio.get_writer(out / f"ep_{ep:05d}_mujoco.mp4", fps=HZ, codec="libx264", macro_block_size=8)
        for k in range(T):
            i = min(k, len(plan.t) - 1)
            if (args.task == "lift" and plan_opts.get("touchdown", True) and touchdown is None and k < len(tags)
                    and tags[k] == "lower" and thermos_down()):
                touchdown = k
                kf = max(k - 5, tags.index("lower"))
                kl = max(kk for kk, tg in enumerate(tags) if tg == "lower") + 1
                ko = max(kk for kk, tg in enumerate(tags) if tg == "open") + 1
                kr = ko + tags.count("retreat")
                gap = {j: plan.body[j][kf] - plan.body[j][kl - 1] for j in ARM_JOINTS}
                for j in ARM_JOINTS:  # the rest of the lower held, the opening as planned from there, then back to the plan
                    plan.body[j][k:kl] = plan.body[j][kf]
                    plan.body[j][kl:ko] += gap[j]
                    for kk in range(ko, kr):
                        plan.body[j][kk] += gap[j] * (1.0 - quintic((kk - ko + 1) / (kr - ko)))
                inject({n: plan.body[n][k:] for n in names}, base_h)
            if k < len(tags) and tags[k] in CLOSE_LOOP and k % 10 == 0 and not (touchdown is not None and tags[k] == "lower"):
                Pn = np.eye(4)
                Pn[:3, :3] = data.xmat[pelvis].reshape(3, 3)
                Pn[:3, 3] = data.xpos[pelvis]
                corr = np.linalg.inv(Pn) @ P0
                # every later target moves with it, so the reference never jumps back
                rot = None
                if args.task == "lift" and tags[k] in ("hold", "lower") and plan_opts.get("stand_up", STAND_UP_GAIN) > 0:
                    a = P0[:3, :3].T @ data.xmat[obj_ids["thermos"]].reshape(3, 3)[:, 2]  # its axis, in the plan's frame
                    e = np.cross(a, [0.0, 0.0, 1.0])
                    if np.linalg.norm(e) > 1e-6:
                        ang = math.atan2(np.linalg.norm(e), a[2]) * plan_opts.get("stand_up", STAND_UP_GAIN)
                        stand_up = _rotvec(e / np.linalg.norm(e) * ang) @ stand_up
                        total = math.acos(np.clip((np.trace(stand_up) - 1) / 2, -1, 1))
                        if total > math.radians(STAND_UP_MAX_DEG):  # never more than this off the plan's hand
                            w_, v_ = _rot_axis_angle(stand_up)
                            stand_up = _rotvec(w_ * math.radians(STAND_UP_MAX_DEG))
                    rot = stand_up
                plan.replan(k, len(tags), corr, {j: plan.body[j][max(k - 1, 0)] for j in plan.body}, rot=rot)
                pos = {n: plan.body[n][k:] for n in names}
                inject(pos, base_h)
            stt = state(t_ns)
            tg = runtime.step(stt, t_ns)
            body = tg or defaults
            fingers = {j: float(plan.hand[s][i][c]) for s in SIDES for c, j in enumerate(HANDS[s])}
            rec["t"].append(len(rec["t"]) / HZ)
            rec["q_body"].append([stt.positions[n] for n in names])
            rec["dq_body"].append([stt.velocities[n] for n in names])
            for s in SIDES:
                rec[f"q_hand_{s}"].append([float(data.qpos[hand_qpos[j]]) for j in HANDS[s]])
                rec[f"target_hand_{s}"].append([fingers[j] for j in HANDS[s]])
            rec["target_body"].append([body[n] for n in names])
            rec["token"].append(runtime._token.copy())
            rec["base_quat_wxyz"].append(data.xquat[pelvis].tolist())
            rec["base_pos"].append(data.xpos[pelvis].tolist())
            rec["ang_vel_b"].append(list(stt.angular_velocity) if hasattr(stt, "angular_velocity") else list(plant.imu().gyroscope))
            rec["init_base_quat"].append(list(getattr(runtime, "_init_base_quat", (1.0, 0.0, 0.0, 0.0))))
            rec["init_ref_quat"].append(list(getattr(runtime, "_init_ref_quat", (1.0, 0.0, 0.0, 0.0))))
            rec["ref_body"].append([plan.body[n][i] for n in names])
            rec["objects"].append([np.r_[data.xpos[obj_ids[n]], data.xquat[obj_ids[n]]] for n in placed])
            rec["bodies"].append(np.c_[data.xpos[robot_bodies], data.xquat[robot_bodies]])
            tick(body, fingers)
            touch_check(tags[min(k, len(tags) - 1)])
            t_ns += int(1e9 / HZ)
            R = data.xmat[pelvis].reshape(3, 3)
            tilt_max = max(tilt_max, float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))))
            camera_clearance()
            z_min = min(z_min, float(data.xpos[pelvis][2]))
            if viewer is not None and k % 2 == 0:
                renderer.update_scene(data, cam)
                viewer.append_data(renderer.render())
            if data.xpos[pelvis][2] < 0.45:
                break
        if viewer is not None:
            viewer.close()
        final = {n: np.r_[data.xpos[obj_ids[n]], data.xquat[obj_ids[n]]] for n in placed}
        ok, why = plan.judge({n: v.copy() for n, v in final.items()}, placed, z_min)
        if clear["thermos"] < CLEAR_THERMOS_M or clear["hand"] < CLEAR_HAND_M:
            ok, why = False, f"too close to the ZED (thermos {clear['thermos']:.2f} m, hand {clear['hand']:.2f} m)"
        clean = {}
        if "thermos" in placed and "lift" in tags:  # a clean grasp: not shoved about by the closing hand, held upright
            ti = list(placed).index("thermos")
            O = np.array([o[ti] for o in rec["objects"][len(rec_walk):]])
            clean["shove_m"] = round(float(np.linalg.norm(O[min(tags.index("lift"), len(O) - 1), :2] - O[0, :2])), 4)
            held = [k for k, tg in enumerate(tags) if tg in ("lift", "hold", "carry", "lower") and k < len(O)]
            clean["tilt_held_deg"] = round(max((_tilt_deg(O[k, 3:]) for k in held), default=0.0), 1)
            if ok and clean["shove_m"] > SHOVE_MAX_M:
                ok, why = False, f"thermos shoved {100 * clean['shove_m']:.1f} cm by the grasp"
            elif ok and clean["tilt_held_deg"] > TILT_HELD_MAX_DEG:
                ok, why = False, f"thermos tilted {clean['tilt_held_deg']:.0f} deg in the hand"
            if args.task == "lift":  # it must have come up off the table as planned
                clean["rise_m"] = round(float(O[:, 2].max() - O[0, 2]), 4)
                need = max(LIFT_MIN_M, plan.info["grip"]["lift_m"] - 0.04)
                if ok and clean["rise_m"] < need:
                    ok, why = False, f"thermos rose only {100 * clean['rise_m']:.1f} cm"
        clean["touch"] = {k_: [round(1000 * d_, 1), ph_] for k_, (d_, ph_) in touches.items()}
        if ok and touches:
            k_ = max(touches, key=lambda x: touches[x][0])
            ok, why = False, f"touched: {k_} ({1000 * touches[k_][0]:.1f} mm, {touches[k_][1]})"
        meta = dict(episode=ep, task=args.task, prompt=str(rng.choice(PROMPTS[args.task])), success=bool(ok), why=why,
                    fell=z_min < 0.55, pelvis_tilt_max_deg=round(tilt_max, 1), frames=len(rec["t"]),
                    zed_clearance_m={k: round(v, 3) for k, v in clear.items() if v < 9.0}, clean=clean,
                    contact=dict(cone=args.contact, impratio=args.impratio),
                    seconds_wall=round(time.time() - t_wall, 1), draw=draw, plan=plan.info, base_h=round(base_h, 4),
                    room_from_robot=room_from_robot.round(6).tolist(), objects=list(placed),
                    names_body=list(names), names_hand_left=list(HANDS["left"]), names_hand_right=list(HANDS["right"]),
                    body_names=[model.body(i).name for i in robot_bodies], physics_dt_s=DT, sonic_mode=robot_mode)
        np.savez_compressed(out / f"ep_{ep:05d}.npz", **{k: np.asarray(v, dtype=np.float32) for k, v in rec.items()})
        (out / f"ep_{ep:05d}.json").write_text(json.dumps(meta, indent=1))
        summary.append(meta)
        print("EP " + json.dumps({k: meta[k] for k in ("episode", "success", "why", "fell", "pelvis_tilt_max_deg",
                                                     "frames", "seconds_wall")}), flush=True)
    ok = sum(m["success"] for m in summary)
    print(f"SUMMARY {ok}/{len(summary)} successful ({args.task}, seed {args.seed})", flush=True)
    (out / f"summary_{args.seed}.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
