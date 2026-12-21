"""A fine-tuned GR00T driving the G1 in the simulated table scene, closed loop, the way the robot runs it: the
observation packed by Controls' GR00T wire (ethrc_gr00t_wire: its embodiment table and client, as the decoupled-inference
bridge sends it), the ZED image from render_server.py (an image several ticks old, as the ZED's latency), a call every
0.4 s (2.5 Hz, the bridge's default), the reply's frames that came due during the call dropped, the motion tokens
streamed into SONIC's latent input (LatentInput, gear-sonic-v1.1) and the hand targets to the Dex3 drives, but a hand's
frame with a value past its joint's limit refused whole, as the bridge does (hand_limits.py). Physics as
gen_mj.py (Controls' MuJoCo G1, 5 ms), with the same draw of stance, objects and their physics, from other seeds.

    python vla/eval_mj.py --task pick --episodes 20 --seed 9000 --server tcp://127.0.0.1:5550 --out OUT [--video 4]

--ood NAME changes the image, the camera, the table or the instruction as ood.py says, on the same scenes, or puts the
robot, the thermos and the basket at their marks with one of them off it (ood.py's placement conditions). Every result
says where the things stood in the robot's frame and whether the scripted arm could do the pick from there (reachable).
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
VIDEO_EVERY = 2  # review videos: a frame every 2 ticks (25 fps)
DT = 0.005
SIDES = ("left", "right")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--task", choices=("pick", "push_basket", "lift"), default="pick")
    p.add_argument("--contact", choices=("pyramidal", "elliptic"), default="elliptic", help="as gen_mj.py")
    p.add_argument("--impratio", type=float, default=10.0)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=9000)
    p.add_argument("--server", default="tcp://127.0.0.1:5550")
    p.add_argument("--render", default="tcp://127.0.0.1:5560")
    p.add_argument("--out", required=True)
    p.add_argument("--seconds", type=float, default=18.0)
    p.add_argument("--latency-ticks", type=int, default=8, help="the call's round trip, in 20 ms frames")
    p.add_argument("--image-delay-ticks", type=int, default=2)
    p.add_argument("--head-deg", type=float, default=0.0)
    p.add_argument("--video", type=int, default=0)
    p.add_argument("--walk", action="store_true", help="start 0.6-1.0 m back from the stance, turned (gen_mj.py --walk)")
    p.add_argument("--hand-state", choices=("dataset", "wire"), default="dataset",
                   help="the hands' state columns: as GEAR-SONIC's exporter writes them (index, middle, thumb: what the "
                        "model was trained on, and the wire's order from Controls #596) or as Controls' wire packed them "
                        "before it (thumb, middle, index)")
    p.add_argument("--start", choices=("defaults", "planner"), default="defaults",
                   help="how SONIC holds the robot before the policy starts: its default pose as a still reference (as "
                        "gen_mj.py's episodes start), or the planner's idle stand (as the robot stands before a task)")
    p.add_argument("--idle-seconds", type=float, default=1.5, help="how long SONIC stands before the policy's first call")
    p.add_argument("--ood", default="none", help="an out-of-distribution check (ood.CONDITIONS)")
    p.add_argument("--policy-video", type=int, default=0,
                   help="episodes whose images as sent to the policy (2.5 Hz) are written as a video, the first also as a png")
    p.add_argument("--controls", default=os.path.expanduser("~/controls/ros2_ws/src"))
    p.add_argument("--bundle", default=os.path.expanduser("~/sonic/gear-sonic-v1.1"))
    p.add_argument("--desc", default=os.path.expanduser(f"~/humanoid-urdf/{ROBOT}"))
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    src = Path(args.controls)
    sys.path[:0] = [str(src / "body/ethrc_policy_core"), str(src / "contracts/ethrc_ssot"),
                    str(src / "contracts/ethrc_gr00t_wire"), str(src / "contracts/ethrc_control_contract"),
                    str(src / "sim/ethrc_sim"), str(HERE), str(HERE.parent / "real2sim/sim")]
    import msgpack
    import msgpack_numpy
    import mujoco
    import onnxruntime as ort
    import zmq

    _session = ort.InferenceSession

    def one_thread_session(path, sess_options=None, providers=None, **kw):
        so = sess_options or ort.SessionOptions()
        so.intra_op_num_threads = so.inter_op_num_threads = 1
        return _session(path, sess_options=so, providers=providers, **kw)

    ort.InferenceSession = one_thread_session
    import ethrc_sim.unitree_plant as up
    from ethrc_gr00t_wire import embodiments
    from ethrc_gr00t_wire.client import Endpoint, Gr00tClient
    from ethrc_policy_core.robot_state import RobotState
    from ethrc_policy_core.sonic import motion as motions
    from ethrc_policy_core.sonic.runtime import LatentInput, PlannerInput, Reference, SonicRuntime, Source
    from camera import thermos_axis, torso_to_camera
    from kinematics import Urdf
    from plan import plan_episode
    from scene import _gap_m, draw_scene, thermos_spin_deg
    import hand_limits
    import policy_image
    import ood

    hand_lim = hand_limits.limits()
    # the bridge calls at 2.5 Hz, but never before the last call came back
    call_every = max(int(HZ / 2.5), args.latency_ticks)

    cond = ood.CONDITIONS[args.ood]
    args.head_deg = cond.get("head_deg", args.head_deg)
    args.image_delay_ticks = cond.get("image_delay_ticks", args.image_delay_ticks)
    from gen_mj import CLEAR_HAND_M, CLEAR_THERMOS_M, HAND_KD, HAND_KP, HAND_TAU, HANDS, PROMPTS, Scene, yaw_R

    desc_dir = Path(args.desc)
    actuators = desc_dir / "actuators.yaml"
    mjcf = desc_dir / f"{ROBOT}_description" / f"{ROBOT}.xml"
    runtime = SonicRuntime(Path(args.bundle), actuators=str(actuators), providers=["CPUExecutionProvider"])
    space = runtime.bundle.latent_space if hasattr(runtime.bundle, "latent_space") else None
    space_id = getattr(space, "space_id", "sonic.nvidia.com/v1.1")
    bj = {j.name: j for j in runtime.bundle.joints}
    names = runtime.joint_names
    kp = np.array([bj[n].stiffness_nm_per_rad for n in names])
    kd = np.array([bj[n].damping_nm_s_per_rad for n in names])
    defaults = {n: bj[n].default_position_rad for n in names}
    planner_every = round(runtime.bundle.control_frequency_hz / runtime.bundle.planner.planner_frequency_hz)
    scene = Scene(HERE / "assets")
    T_tc = torso_to_camera(HERE / "assets" / "g1.urdf", math.radians(args.head_deg))
    cfg = scene.cfg
    # a box in the basket's place (ood.py's box conditions): its walls in the physics, its outline where it is put down and
    # in the check; the scene's draw stays the basket's, so the scenes stay the plain evaluation's
    cfg_box = cfg
    stand_in = cond.get("look", {}).get("basket_as") or {}
    if stand_in.get("kind") == "box":
        cfg_box, scene.pieces["basket"] = ood.box_geometry(cfg, stand_in["size"])
    plan_urdf = Urdf(HERE / "assets" / "g1.urdf")
    stand = np.eye(4)
    stand[2, 3] = 0.764  # gen_mj.STAND_BASE_H

    def feasible(rfr: np.ndarray, poses: dict, r=None) -> bool:
        """As gen_mj.py: only the scenes the scripted arm can do from where the robot stands (the training data's)."""
        objs = {n: np.linalg.inv(rfr @ stand) @ T for n, T in poses.items()}
        r = np.random.default_rng(int(rng.integers(2**31))) if r is None else r
        return plan_episode(args.task, plan_urdf, dict(defaults), objs, cfg, r, list(names), {"check": True}).ok

    client = Gr00tClient(Endpoint.parse(args.server), None)
    client.ping(5.0)
    configs = client.get_modality_config(10.0)
    robot = embodiments.Robot(
        tuple(embodiments.RobotJoint(j, j, "body") for j in names)
        + tuple(embodiments.RobotJoint(j, j, f"hand_{s}") for s in SIDES for j in HANDS[s]),
        tuple(embodiments.RobotHand(s, "dex3-1", HANDS[s]) for s in SIDES))
    layout = embodiments.layout(configs, robot)
    print("served:", layout.embodiment, "video", layout.video_keys, "horizon", layout.horizon, flush=True)
    rsock = zmq.Context().socket(zmq.REQ)
    rsock.connect(args.render)

    look = {}  # this episode's look for the renderer (the thermos' turn about its axis)

    def render(req):
        req = {**req, "look": look}
        rsock.send(msgpack.packb(req, default=msgpack_numpy.encode))
        r = msgpack.unpackb(rsock.recv(), object_hook=msgpack_numpy.decode, raw=False)
        if "error" in r:
            raise RuntimeError(r["error"])
        return r["image"]

    rng = np.random.default_rng(args.seed)
    results = []
    for ep in range(args.episodes):
        t0 = time.time()
        task = cfg["tasks"][args.task]
        yaw, off, rfr, room_xy, poses, _ = draw_scene(cfg, args.task, rng, None if args.walk else feasible, args.walk)
        if "place" in cond:  # drawn all the same, so the physics, instruction and look stay the plain evaluation's
            yaw, rfr, room_xy, poses = ood.place_scene(cfg_box, cond["place"], np.random.default_rng([args.seed, ep, 1]))
            if args.task == "lift":  # the thermos at its mark, no basket
                room_xy.pop("basket", None)
                poses.pop("basket", None)
        where = dict(reachable=bool(feasible(rfr, poses, np.random.default_rng([args.seed, ep, 2]))),
                     pelvis_side_m=round(float(rfr[1, 3] - cfg["tasks"][args.task]["pelvis_xy_m"][1]), 3))
        robot_from_room = np.linalg.inv(rfr)
        placed = {n: robot_from_room @ T for n, T in poses.items()}
        for n, T in placed.items():  # in the robot's frame at its stance: x ahead, y left
            where[f"{n}_xy_robot_m"] = T[:2, 3].round(3).tolist()
            where[f"{n}_yaw_robot_deg"] = round(math.degrees(math.atan2(T[1, 0], T[0, 0])), 1)
        if {"thermos", "basket"} <= placed.keys():
            where["gap_m"] = round(float(_gap_m(cfg_box, room_xy)), 3)
        physics = {f"{n}_mass": float(rng.uniform(*cfg["objects"][n]["mass_range_kg"])) for n in placed}
        physics.update({f"{n}_friction": float(rng.uniform(*cfg["objects"][n]["friction_range"])) for n in placed})
        prompt = str(rng.choice(PROMPTS[args.task]))
        prompt = cond.get("prompt", prompt)  # drawn all the same: the scenes stay the plain evaluation's
        look = {"spin": {"thermos": thermos_spin_deg(rng, HERE / "assets")}} if "thermos" in placed else {}
        look.update(cond.get("look", {}))
        perturb = ood.Image(cond.get("image"), np.random.default_rng([args.seed, ep]))
        original = up.add_environment

        def add_env(spec, environment):
            original(spec, environment)
            for s in SIDES:
                for j in HANDS[s]:
                    jt = spec.joint(j)
                    jt.armature, jt.damping, jt.frictionloss = 1e-3, [HAND_KD, 0.0, 0.0], 0.04
            scene.build(spec, rfr, placed, physics)

        up.add_environment = add_env
        try:
            plant = up.UnitreePlant(mjcf, actuators, up.ImuNames("imu_in_pelvis", "imu-pelvis-angular-velocity",
                                                                 "imu-pelvis-linear-acceleration"),
                                    "free", timestep=DT, environment="empty")
        finally:
            up.add_environment = original
        model, data = plant.model, plant.data
        if args.contact == "elliptic":
            model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        model.opt.impratio = args.impratio
        motors = {m.joint: m for m in plant.motors}
        jid = lambda j: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)  # noqa: E731
        hand_q = {j: int(model.jnt_qposadr[jid(j)]) for s in SIDES for j in HANDS[s]}
        hand_d = {j: int(model.jnt_dofadr[jid(j)]) for s in SIDES for j in HANDS[s]}
        pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        rb = [i for i in range(1, model.nbody) if model.body(i).name not in placed]
        body_names = [model.body(i).name for i in rb]
        oid = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in placed}
        torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        hand_ids = [i for i in range(model.nbody) if "_hand_" in model.body(i).name or "wrist_yaw" in model.body(i).name]
        clear = {"thermos": 9.0, "hand": 9.0}
        mujoco.mj_resetData(model, data)
        plant.pose(defaults)
        if args.walk:
            back, side, turn = rng.uniform(0.6, 1.0), rng.uniform(-0.2, 0.2), math.radians(rng.uniform(-15.0, 15.0))
            data.qpos[0:2] = [-back, side]
            data.qpos[3:7] = [math.cos(turn / 2), 0.0, 0.0, math.sin(turn / 2)]
        plant.lift(0.0)
        mujoco.mj_forward(model, data)
        target = np.array([defaults[n] for n in names])
        fingers = {j: 0.0 for j in hand_q}

        def state(t_ns):
            imu = plant.imu()
            return RobotState({n: float(data.qpos[motors[n].qpos]) for n in names},
                              {n: float(data.qvel[motors[n].dof]) for n in names},
                              tuple(float(v) for v in imu.quaternion), tuple(float(v) for v in imu.gyroscope), t_ns)

        def physics_tick():
            for _ in range(round(runtime.dt / DT)):
                q = np.array([data.qpos[motors[n].qpos] for n in names])
                dq = np.array([data.qvel[motors[n].dof] for n in names])
                tau = kp * (target - q) - kd * dq
                req = [0.0] * len(plant.motors)
                for n, tq in zip(names, tau, strict=True):
                    req[motors[n].index] = motors[n].sign * float(tq)
                plant.step(req, {hand_d[j]: float(np.clip(HAND_KP * (fingers[j] - data.qpos[hand_q[j]]), -HAND_TAU, HAND_TAU))
                                 for j in hand_q})

        runtime.reset(state(0))
        hist = []
        hand_plan = {}
        refused = {s: 0 for s in SIDES}  # hand frames the bridge would not send
        seq, tick = 0, 0
        frames_ego, frames_obs, frames_pol = [], [], []
        n_ticks = int(args.seconds * HZ)
        idle_ticks = int(args.idle_seconds * HZ)
        calls, call_s = 0, 0.0
        last_img = None
        for tick in range(n_ticks + idle_ticks):
            t_ns = int(tick * 1e9 / HZ)
            hist.append((np.c_[data.xpos[rb], data.xquat[rb]].copy(),
                         {n: np.r_[data.xpos[oid[n]], data.xquat[oid[n]]].copy() for n in placed}))
            if tick < idle_ticks and args.start == "planner":  # SONIC's planner stands the robot, as on the robot
                seq += 1
                runtime.set_reference(Reference(seq, 10**18, PlannerInput("idle", 0.0)))
                if tick % planner_every == 0:
                    runtime.planner_tick()
            elif tick < idle_ticks:  # SONIC holds its default pose, as gen_mj.py's episodes start
                if tick == 0:
                    pos = np.tile([defaults[n] for n in names], (idle_ticks + 60, 1))
                    m = motions.Motion(pos, np.zeros_like(pos), np.tile([0.0, 0.0, 0.75], (len(pos), 1)),
                                       np.tile([1.0, 0.0, 0.0, 0.0], (len(pos), 1)), name="still")
                    with runtime._lock:
                        runtime._source = Source.PLANNER
                        runtime._seed = None
                        runtime._pending = (m, 0)
                        runtime._plan = motions.Motion.empty(len(names), "planner")
                        runtime._motion = motions.Motion.empty(len(names))
                        runtime._request_mode = "scripted"
                        runtime._command_mode_id = runtime._mode_ids["joints"]
                        runtime._reinitialize_heading = True
            if tick < idle_ticks:
                pass
            elif (tick - idle_ticks) % call_every == 0:
                if tick == idle_ticks:  # the task starts; serve.py takes a reset within 3 s of a call for a reconnection
                    time.sleep(3.1)
                    client.reset(5.0)
                k_img = max(tick - args.image_delay_ticks, 0)
                img = render(dict(bodies=hist[k_img][0], body_names=body_names, objects=hist[k_img][1], rfr=rfr,
                                  task=args.task, head_deg=args.head_deg))
                img = perturb(img)
                last_img = img
                if ep < args.policy_video:
                    frames_pol.append(img)
                stt = state(t_ns)
                state_msg = {}
                for g in layout.state_groups:
                    ids = list(g.joint_ids)
                    if args.hand_state == "dataset" and g.key.endswith("_hand"):
                        side = g.key.split("_")[0]
                        ids = [f"{side}_hand_{f}_joint" for f in ("index_0", "index_1", "middle_0", "middle_1",
                                                                   "thumb_0", "thumb_1", "thumb_2")]
                    vals = [data.qpos[motors[j].qpos] if j in motors else data.qpos[hand_q[j]] for j in ids]
                    state_msg[g.key] = np.asarray(vals, dtype=np.float32).reshape(1, 1, -1)
                if layout.projected_gravity_key:
                    w, x, y, z = stt.base_quat
                    Rq = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                                   [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                                   [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
                    state_msg[layout.projected_gravity_key] = (Rq.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32).reshape(1, 1, 3)
                msg = {"video": {k: np.ascontiguousarray(img)[None, None] for k in layout.video_keys}, "state": state_msg,
                       "language": {layout.language_key: [[prompt]]} if layout.language_key else {}}
                c0 = time.time()
                chunk = client.get_action(msg, layout.action_spec, 10.0)
                call_s += time.time() - c0
                calls += 1
                L = args.latency_ticks
                def frames(key):  # [horizon, width], with or without the batch axis
                    v = np.asarray(chunk[key])
                    return v[0] if v.ndim == 3 else v

                tokens = frames(layout.token_key)
                seq += 1
                runtime.set_reference(Reference(seq, 10**18, LatentInput(tick + L, space_id, tokens[L:].astype(np.float32))))
                for h in layout.hand_actions:
                    vals = frames(h.key)
                    side = "left" if "left" in h.key else "right"
                    for i in range(L, len(vals)):
                        hand_plan[(side, tick + i)] = vals[i]
            if tick >= idle_ticks and ep < args.video and (tick - idle_ticks) % VIDEO_EVERY == 0:
                # the head camera and the scene at 25 fps, real time; what the policy's crop leaves out darkened
                if (tick - idle_ticks) % call_every == 0:
                    f_ = np.array(img, dtype=np.uint8, copy=True)
                else:
                    k_img = max(tick - args.image_delay_ticks, 0)
                    f_ = perturb(render(dict(bodies=hist[k_img][0], body_names=body_names, objects=hist[k_img][1],
                                             rfr=rfr, task=args.task, head_deg=args.head_deg)))
                frames_ego.append(policy_image.shade_outside(f_) if f_.shape[:2] == policy_image.SOURCE_HW else f_)
                frames_obs.append(render(dict(bodies=hist[-1][0], body_names=body_names, objects=hist[-1][1], rfr=rfr,
                                              task=args.task, head_deg=args.head_deg, observer=True)))
            for s in SIDES:
                v = hand_plan.get((s, tick))
                if v is None:
                    continue
                if hand_limits.outside(v, hand_lim[f"{s}_hand_joints"]):  # the hand stays at its last target
                    refused[s] += 1
                    continue
                for c, j in enumerate(HANDS[s]):
                    fingers[j] = float(v[c])
            tg = runtime.step(state(t_ns), t_ns)
            if tg is not None:
                target = np.array([tg[n] for n in names])
            physics_tick()
            Tt = np.eye(4)
            Tt[:3, :3] = data.xmat[torso_id].reshape(3, 3)
            Tt[:3, 3] = data.xpos[torso_id]
            cam = (Tt @ T_tc)[:3, 3]
            clear["hand"] = min(clear["hand"], float(np.min(np.linalg.norm(data.xpos[hand_ids] - cam, axis=1))))
            if "thermos" in oid:
                pts = thermos_axis(np.r_[data.xpos[oid["thermos"]], data.xquat[oid["thermos"]]], cfg["objects"]["thermos"]["height_m"])
                clear["thermos"] = min(clear["thermos"], float(np.min(np.linalg.norm(pts - cam, axis=1))))
            if data.xpos[pelvis][2] < 0.45:
                break
        final = {n: np.r_[data.xpos[oid[n]], data.xquat[oid[n]]] for n in placed}
        fell = bool(data.xpos[pelvis][2] < 0.55)
        if args.task == "pick":
            b, th = final["basket"], final["thermos"]
            w_, x_, y_, z_ = b[3:]
            Rb = np.array([[1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - w_ * z_), 2 * (x_ * z_ + w_ * y_)],
                           [2 * (x_ * y_ + w_ * z_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ - w_ * x_)],
                           [2 * (x_ * z_ - w_ * y_), 2 * (y_ * z_ + w_ * x_), 1 - 2 * (x_ * x_ + y_ * y_)]])
            loc = Rb.T @ (th[:3] - b[:3])
            rim = np.array(cfg_box["objects"]["basket"]["rim_corners_local"])
            ok = bool(not fell and rim[:, 0].min() + 0.02 < loc[0] < rim[:, 0].max() - 0.02
                      and rim[:, 1].min() + 0.02 < loc[1] < rim[:, 1].max() - 0.02
                      and th[2] - b[2] < min(0.20, cfg_box["objects"]["basket"]["rim_m"]))
            moved = float(np.linalg.norm(th[:3] - placed["thermos"][:3, 3]))
            detail = dict(thermos_in_basket_local=loc.round(3).tolist(), thermos_moved_m=round(moved, 3),
                          thermos_lifted=bool(max(h[1]["thermos"][2] for h in hist) - placed["thermos"][2, 3] > 0.05))
        elif args.task == "lift":  # up off the table, then back down upright about where it stood, and let go
            th, p0 = final["thermos"], placed["thermos"][:3, 3]
            rise = float(max(h[1]["thermos"][2] for h in hist) - p0[2])
            w_, x_, y_, z_ = th[3:]
            upright = 1 - 2 * (x_ * x_ + y_ * y_) > math.cos(math.radians(15))
            held = False
            for c in data.contact[:data.ncon]:
                bs = {int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])}
                if oid["thermos"] in bs and any(model.body(b_).name.startswith(("right_hand_", "right_wrist")) for b_ in bs):
                    held = True
            moved = float(np.linalg.norm(th[:2] - p0[:2]))
            ok = bool(not fell and rise >= 0.06 and upright and abs(th[2] - p0[2]) < 0.02 and not held)
            detail = dict(thermos_rise_m=round(rise, 3), thermos_lifted=rise > 0.05, thermos_upright=bool(upright),
                          thermos_moved_m=round(moved, 3), thermos_dz_m=round(float(th[2] - p0[2]), 3), released=not held)
        else:
            b = final["basket"]
            d = b[:3] - placed["basket"][:3, 3]
            w_, x_, y_, z_ = b[3:]
            upright = 1 - 2 * (x_ * x_ + y_ * y_) > math.cos(math.radians(15))
            ok = bool(not fell and upright and d[1] >= 0.06 and abs(d[0]) < 0.08 and d[2] > -0.05)
            detail = dict(basket_moved_m=d.round(3).tolist(), basket_upright=bool(upright))
        too_close = clear["thermos"] < CLEAR_THERMOS_M or clear["hand"] < CLEAR_HAND_M
        ok = ok and not too_close
        detail.update(zed_clearance_m={k: round(v, 3) for k, v in clear.items() if v < 9.0}, too_close_to_zed=too_close)
        edge_x = cfg["table"]["center_xy_m"][0] - cfg["table"]["half_xy_m"][0]
        r = dict(episode=ep, task=args.task, ood=args.ood, prompt=prompt, success=ok, fell=fell, calls=calls,
                 mean_call_s=round(call_s / max(calls, 1), 3), hand_frames_refused=refused, seconds_wall=round(time.time() - t0, 1),
                 pelvis_to_edge_m=round(float(edge_x - rfr[0, 3]), 3), stance_yaw_deg=round(math.degrees(yaw), 1), **where,
                 **detail)
        results.append(r)
        print("EVAL " + json.dumps(r), flush=True)
        if frames_ego:
            import imageio.v2 as imageio

            for nm, fr in (("ego", frames_ego), ("observer", frames_obs)):
                w = imageio.get_writer(out / f"eval_{args.task}_{ep:03d}_{nm}.mp4", fps=HZ / VIDEO_EVERY, codec="libx264",
                                       macro_block_size=8)
                for f_ in fr:  # 25 fps, real time
                    w.append_data(f_)
                w.close()
        if frames_pol:
            import imageio.v2 as imageio

            imageio.imwrite(out / f"eval_{args.task}_{ep:03d}_policy.png", frames_pol[0])
            w = imageio.get_writer(out / f"eval_{args.task}_{ep:03d}_policy.mp4", fps=HZ / VIDEO_EVERY, codec="libx264",
                                   macro_block_size=8)
            for f_ in frames_pol:  # each image held until the next call's, real time
                for _ in range(round(call_every / VIDEO_EVERY)):
                    w.append_data(policy_image.shade_outside(f_))
            w.close()
    ok = sum(r["success"] for r in results)
    tag = "" if args.ood == "none" else f" ood {args.ood}"
    print(f"EVAL SUMMARY {args.task}{tag}: {ok}/{len(results)} successful, {sum(r['fell'] for r in results)} fell", flush=True)
    (out / f"eval_{args.task}_{args.seed}.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
