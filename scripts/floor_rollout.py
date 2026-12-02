"""Open-loop floor rollouts of V1 robot recordings (exp: gantry world model, step 1).

From many start times inside the policy-active windows of robot bags, each env starts from the robot's measured
state on the floor (joints from the drives, attitude and rate from the IMU, base height from the lowest collision
point, base velocity from the stance foot held still), then plays the bag's COMMAND frames open loop through the
measured command path for --horizon-s, at the bag's own drive gains (solver PD at those gains). Half the envs also
carry the rope force estimated from the leg torques (a vertical tension program on the shoulders). The drives'
readings and the IMU are compared with the robot's at every step.

One sim per process (Isaac Lab): one asset variant and one drive-gain group per call; run.sh loops over them.
usage: python scripts/floor_rollout.py --bags DIR --windows JSON --variant give --group 0 --out DIR
       python scripts/floor_rollout.py --bags DIR --windows JSON --list-groups
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

VARIANTS = {"rigid": dict(joint_give=()), "give": dict(joint_give=None),
            "give_ankle": dict(joint_give=None, ankle_compliance=True)}


def quat_mul(a, b):  # xyzw
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def quat_rot(q, v):  # xyzw, rotate v
    u, w = q[..., :3], q[..., 3:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def yaw_free(q):
    """The attitude without its heading: rotate the quaternion by minus its yaw (xyzw)."""
    x, y, z, w = np.moveaxis(q, -1, 0)
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    rz = np.stack([np.zeros_like(yaw), np.zeros_like(yaw), np.sin(-yaw / 2), np.cos(-yaw / 2)], -1)
    out = quat_mul(rz, q)
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def interp_rows(t, tt, x):
    return np.stack([np.interp(t, tt, x[:, k]) for k in range(x.shape[1])], -1)


def load_windows(args, desc):
    from humanoid_sim.replay.bag import BagCapture

    drives = list(desc.drives)
    out = []
    for rec in json.loads(Path(args.windows).read_text()):
        bag_dir = Path(args.bags) / rec["id"]
        if not (bag_dir / "metadata.yaml").exists():
            import sys
            print(f"[floor] missing bag {rec['id']}, skipped", file=sys.stderr, flush=True)
            continue
        for a, b in rec["windows"]:
            ws = ((a - rec["bag_start_ns"]) / 1e9, (b - rec["bag_start_ns"]) / 1e9)
            try:
                cap = BagCapture(bag_dir, drives=drives, window_s=ws)
                gains = cap.gains()
                cap.commands()
            except Exception as ex:  # noqa: BLE001
                import sys
                print(f"[floor] {rec['id']} window {ws}: {ex}", file=sys.stderr, flush=True)
                continue
            key = tuple((d, round(gains[d].stiffness, 3), round(gains[d].damping, 4)) for d in drives)
            out.append(dict(rec=rec, cap=cap, start=a, end=b, key=key))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bags", required=True)
    ap.add_argument("--windows", required=True)
    ap.add_argument("--variant", choices=list(VARIANTS), default="give")
    ap.add_argument("--group", type=int, default=0)
    ap.add_argument("--list-groups", action="store_true")
    ap.add_argument("--assets", default="outputs/assets")
    ap.add_argument("--solver", default="kamino")
    ap.add_argument("--period-ms", type=float, default=5.0)
    ap.add_argument("--horizon-s", type=float, default=1.0)
    ap.add_argument("--stride-s", type=float, default=0.5)
    ap.add_argument("--max-envs", type=int, default=2048)
    ap.add_argument("--ankle-spring", type=float, default=150.0, help="N m/rad per crank (give_ankle)")
    ap.add_argument("--ankle-damping", type=float, default=0.3, help="N m s/rad per crank (give_ankle)")
    ap.add_argument("--out", default="outputs/floor")
    ap.add_argument("--source", choices=("drive", "command"), default="drive",
                    help="drive: each drive's recorded position demand (0x6062); command: COMMAND frames + command path")
    ap.add_argument("--rope-scales", default="0,1", help="comma list: each start runs once per scale of the rope estimate")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    from humanoid_sim.model.asset import asset_dir, asset_meta, load_profile
    from humanoid_sim.model.description import Description

    desc = Description.load("ethrc_v1")
    wins = load_windows(args, desc)
    keys = sorted({w["key"] for w in wins})
    if args.list_groups:
        print(json.dumps({"groups": len(keys), "windows": [[w["rec"]["id"], keys.index(w["key"])] for w in wins]}))
        return
    key = keys[args.group]
    wins = [w for w in wins if w["key"] == key]
    drives = list(desc.drives)
    kp_d = np.array([k[1] for k in key]); kd_d = np.array([k[2] for k in key])

    overrides = None
    if args.variant == "give_ankle":
        overrides = {"ankle_compliance": {"stiffness_nm_per_rad": args.ankle_spring,
                                          "damping_nm_s_per_rad": args.ankle_damping}}
    profile = load_profile("ethrc_v1")  # the asset's key; the spring values go to the sim as overrides
    adir = asset_dir(desc, profile, Path(args.assets), **VARIANTS[args.variant])
    usd = adir / json.loads((adir / "asset.json").read_text())["usd"]
    meta = asset_meta(usd)

    # ---- the starts (host side, before the sim exists) -------------------------------------------------------
    period = int(round(args.period_ms * 1e6))
    steps = int(round(args.horizon_s * 1e9 / period))
    envs = []
    for w in wins:
        t = w["start"] + int(0.2e9)
        while t + steps * period < w["end"] and len(envs) * 2 < args.max_envs:
            envs.append((w, t))
            t += int(args.stride_s * 1e9)
    scales = [float(x) for x in args.rope_scales.split(",")]
    S_ = len(scales)
    envs = envs[: max(1, args.max_envs // S_)]
    if not envs:
        print("[floor] no starts in this group"); return
    n = len(envs)
    E = S_ * n  # env s * n + i: start i with the rope estimate scaled by scales[s]

    from humanoid_sim.model.kinematics import RobotKinematics, _collision_points
    from humanoid_sim.replay.exc import sample_linear
    from humanoid_sim.transmissions.drive_map import DriveJointMap

    joints = list(desc.joints)
    exact = DriveJointMap(desc, joints, drives, dtype=torch.float64)
    standing = np.array([desc.joints[j].standing_offset_rad for j in joints])

    def joints_from_native(native):  # [N, D] drive readings -> [N, J] URDF joint positions (as initial_joint_state)
        nat = torch.as_tensor(native, dtype=torch.float64)
        q = torch.as_tensor(standing, dtype=torch.float64).expand(nat.shape[0], -1).clone()
        q[:, exact._lin_j] = nat[:, exact._lin_d] * exact._lin_s + exact._lin_z
        for _, d_idx, j_idx, tr in exact.ankles:
            q[:, j_idx] = tr.joints_from_cranks(nat[:, d_idx], q[:, j_idx])
        return q.numpy()

    def native_at(w, t):
        pdo = w["cap"].pdo()
        return np.array([sample_linear(pdo[d].t_ns, pdo[d]["native_position_rad"], np.array([t]))[0] for d in drives])

    imu_cache = {}

    def imu_at(w, t):
        cid = id(w["cap"])
        if cid not in imu_cache:
            tr = w["cap"].imu()
            q = tr.orientation_xyzw / np.linalg.norm(tr.orientation_xyzw, axis=1, keepdims=True)
            imu_cache[cid] = (tr.t_ns, q, tr.angular_velocity)
        tt, q, g = imu_cache[cid]
        qi = interp_rows(np.atleast_1d(t), tt, q); qi /= np.linalg.norm(qi, axis=1, keepdims=True)
        return qi, interp_rows(np.atleast_1d(t), tt, g)

    dt_fd = int(10e6)
    Q0 = np.zeros((n, len(joints))); QD0 = np.zeros_like(Q0); Qm = np.zeros_like(Q0); Qp = np.zeros_like(Q0)
    att0 = np.zeros((n, 4)); attm = np.zeros((n, 4)); attp = np.zeros((n, 4)); gyro0 = np.zeros((n, 3))
    stance = np.zeros(n, dtype=int)
    for i, (w, t) in enumerate(envs):
        Q0[i] = joints_from_native(native_at(w, t)[None])[0]
        Qm[i] = joints_from_native(native_at(w, t - dt_fd)[None])[0]
        Qp[i] = joints_from_native(native_at(w, t + dt_fd)[None])[0]
        QD0[i] = (Qp[i] - Qm[i]) / (2 * dt_fd / 1e9)
        qa, ga = imu_at(w, np.array([t - dt_fd, t, t + dt_fd]))
        attm[i], att0[i], attp[i] = yaw_free(qa)
        gyro0[i] = ga[1]
        rope = w["rec"]["rope"]
        fl = np.interp(t, rope["t_ns"], rope["Fz_l"]); fr = np.interp(t, rope["t_ns"], rope["Fz_r"])
        stance[i] = 0 if fl >= fr else 1

    # base height (lowest collision point on the floor) and base velocity (stance sole held still), host FK
    CH = 32  # host FK in chunks of envs (a Newton model with hundreds of replicas is slow to build)
    kin = RobotKinematics(usd, joints, num_envs=CH, base_height_m=0.0)
    body_names = None
    try:
        body_names = [str(lbl).rsplit("/", 1)[-1] for lbl in kin.model.body_label]
    except Exception:  # noqa: BLE001
        pass
    soles = meta["sole_boxes"]
    sole_body = {s["side"]: s["body"] for s in soles}
    B = kin.model.body_count // CH
    root_b = body_names.index("base_link") if body_names and "base_link" in body_names else 0
    body, local, radius = _collision_points(kin)

    def fk(Q, att):
        out = []
        for a in range(0, len(Q), CH):
            q = Q[a:a + CH]
            pad = np.concatenate([q, np.repeat(q[-1:], CH - len(q), 0)]) if len(q) < CH else q
            p = kin.body_poses(torch.as_tensor(pad)).reshape(CH, B, 7)[:len(q)].copy()
            p[:, :, :3] -= p[:, root_b, None, :3]  # Newton spaces the replicas apart: each env's root at the origin
            out.append(p)
        poses = np.concatenate(out)
        pts = quat_rot(poses[:, body, 3:], local[None]) + poses[:, body, :3]  # [n, P, 3], upright base frame
        pts_w = quat_rot(att[:, None, :], pts)
        return poses, pts_w

    poses0, pts0 = fk(Q0, att0)
    base_z = -(pts0[..., 2] - radius[None]).min(axis=1) + 0.0005
    sides = ["l", "r"]
    sb = {s: body_names.index(sole_body[s]) if body_names and sole_body[s] in body_names else None for s in sides}
    posesm, _ = fk(Qm, attm); posesp, _ = fk(Qp, attp)
    vel = np.zeros((n, 3))
    for i in range(n):
        b = sb[sides[stance[i]]]
        if b is None:
            continue
        pm = quat_rot(attm[i], posesm[i, b, :3]); pp = quat_rot(attp[i], posesp[i, b, :3])
        vel[i] = -(pp - pm) / (2 * dt_fd / 1e9)
    omega_w = quat_rot(att0, gyro0)

    # ---- the sim ---------------------------------------------------------------------------------------------
    from humanoid_sim.devices.demand import DriveDemand
    from humanoid_sim.replay.regression import command_latency_ns, drive_commands
    from humanoid_sim.replay.replay import solver_gains_of
    from humanoid_sim.sim import SimCore

    sim = SimCore(usd, device="cuda:0", num_envs=E, robot="ethrc_v1", period_ns=period, solver=args.solver,
                  physics_overrides=overrides)
    plant = sim.plant
    dev, dt = plant.cfg.device, plant.cfg.dtype
    assert list(plant.map.drive_names) == drives, "drive order differs from the description's"
    kp = torch.as_tensor(kp_d, dtype=dt, device=dev); kd = torch.as_tensor(kd_d, dtype=dt, device=dev)
    solver_gains_of(sim, kp, kd)
    kpE, kdE = kp.expand(E, -1), kd.expand(E, -1)
    lat = command_latency_ns(sim)
    cmds = {}
    for w, _ in envs:
        if args.source == "command" and id(w["cap"]) not in cmds:
            c = drive_commands(w["cap"], desc, drives)
            if w["rec"].get("yaw_sign", 1) < 0:  # recorded before the torso yaw sign fix (robot, 11-30)
                raise SystemExit("this bag's yaw command is mirrored against the description: use --source drive")
            cmds[id(w["cap"])] = c

    t0s_all = np.array([t for _, t in envs], dtype=np.int64)

    DEM = None
    if args.source == "drive":  # every env's demand at every step start, sampled once
        DEM = np.zeros((n, steps, len(drives)))
        for i, (w, t) in enumerate(envs):
            pdo = w["cap"].pdo()
            ts = t + np.arange(steps) * period
            DEM[i] = np.stack([sample_linear(pdo[d].t_ns, pdo[d]["position_demand_rad"], ts) for d in drives], 1)

    def targets_at(tt):
        out = np.zeros((n, len(drives)))
        if DEM is not None:
            k = int(round((tt[0] - t0s_all[0]) / period))
            return np.concatenate([DEM[:, min(k, steps - 1)]] * S_)
        for i, (w, _) in enumerate(envs):
            c = cmds[id(w["cap"])]
            k = max(int(np.searchsorted(c.t_ns, tt[i] - lat, side="right")) - 1, 0)
            out[i] = c.position_rad[k]
        return np.concatenate([out] * S_)

    robot = sim.backend.robot
    two = lambda a: np.concatenate([a] * S_)  # noqa: E731
    root = np.concatenate([np.stack([np.zeros(n), np.zeros(n), base_z], 1), att0], 1)
    root_vel = np.concatenate([vel, omega_w], 1)
    ids = torch.arange(E, device=dev)
    pose_e = torch.as_tensor(two(root), dtype=torch.float32, device=dev)
    origins = getattr(sim.backend, "scene", None)
    origins = getattr(origins, "env_origins", None)
    if origins is not None:
        pose_e[:, :3] += origins.to(pose_e.dtype)
    robot.write_root_pose_to_sim_index(root_pose=pose_e)
    robot.write_root_velocity_to_sim_index(root_velocity=torch.as_tensor(two(root_vel), dtype=torch.float32, device=dev))
    sim.write_joint_state(torch.as_tensor(two(Q0), dtype=dt, device=dev), torch.as_tensor(two(QD0), dtype=dt, device=dev))
    t0s = np.array([t for _, t in envs], dtype=np.int64)
    plant.reset(ids, DriveDemand.pd(torch.as_tensor(targets_at(t0s), dtype=dt, device=dev), kpE, kdE))
    sim.t_ns = 0

    # the rope: the estimated tension over the horizon (scaled), 8 breakpoints, on the shoulders (profile harness)
    harness = sim.profile["support"]["harness"]
    for s, scale in enumerate(scales):
        if scale <= 0:
            continue
        for i, (w, t) in enumerate(envs):
            rope = w["rec"]["rope"]
            ts = np.linspace(0, args.horizon_s, 8)
            T = scale * np.interp(t + ts * 1e9, rope["t_ns"], rope["T_n"])
            sim.gantry.hang_tension(torch.tensor([s * n + i], device=dev), 0,
                                    [(float(a), float(max(b, 0.0))) for a, b in zip(ts, T)],
                                    attachment_bodies=harness["shoulders"])

    # ---- step ------------------------------------------------------------------------------------------------
    D = len(drives)
    sim_pos = np.zeros((E, steps, D), np.float32); real_pos = np.zeros((n, steps, D), np.float32)
    sim_att = np.zeros((E, steps, 4), np.float32); sim_gyro = np.zeros((E, steps, 3), np.float32)
    sim_z = np.zeros((E, steps), np.float32)
    real_att = np.zeros((n, steps, 4), np.float32); real_gyro = np.zeros((n, steps, 3), np.float32)
    wall = time.time()
    for k in range(steps):
        tt = t0s + k * period
        plant.submit(DriveDemand.pd(torch.as_tensor(targets_at(tt), dtype=dt, device=dev), kpE, kdE),
                     torch.full((E,), sim.t_ns, dtype=torch.int64, device=dev))
        fb = sim.step()
        sim_pos[:, k] = fb.position_rad.float().cpu().numpy()
        pose = robot.data.root_link_pose_w.torch
        sim_att[:, k] = pose[:, 3:].float().cpu().numpy()
        sim_z[:, k] = pose[:, 2].float().cpu().numpy()
        sim_gyro[:, k] = robot.data.root_com_ang_vel_b.torch.float().cpu().numpy()
    print(f"[floor] {args.variant}{args.tag} group {args.group}: {E} envs x {steps} steps in {time.time() - wall:.1f} s", flush=True)
    for i, (w, t) in enumerate(envs):
        tm = t + (np.arange(steps) + 1) * period
        pdo = w["cap"].pdo()
        real_pos[i] = np.stack([sample_linear(pdo[d].t_ns, pdo[d]["native_position_rad"], tm) for d in drives], 1)
        qa, ga = imu_at(w, tm)
        real_att[i], real_gyro[i] = qa, ga
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"floor_{args.variant}{args.tag}_g{args.group}.npz", sim_pos=sim_pos, real_pos=real_pos,
                        rope_scales=np.array(scales), source=args.source, ankle_spring=args.ankle_spring,
                        ankle_damping=args.ankle_damping,
                        sim_att=sim_att, sim_gyro=sim_gyro, sim_z=sim_z, real_att=real_att, real_gyro=real_gyro,
                        drives=np.array(drives), bag=np.array([w["rec"]["id"] for w, _ in envs]), t_start=t0s,
                        base_z0=base_z, vel0=vel, stance=stance, period_ns=period, latency_ns=lat,
                        rope_mean_n=np.array([np.mean(np.interp(t + np.linspace(0, args.horizon_s, 8) * 1e9,
                                                                w["rec"]["rope"]["t_ns"], w["rec"]["rope"]["T_n"]))
                                              for w, t in envs]),
                        variant=args.variant, solver=args.solver)
    sim.close()


if __name__ == "__main__":
    main()
