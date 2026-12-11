"""Does a recorded episode's SONIC token stream, played back through SONIC's latent input (LatentInput, as the robot's
bridge streams a VLA's tokens), reproduce the episode's motion? Joint error against the recording, on Controls' MuJoCo G1.

    python vla/replay_tokens.py EPISODE.npz [--from-tick 0]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROBOT = "g1_29dof_with_hand_rev_1_0"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("episode", type=Path)
    p.add_argument("--controls", default=os.path.expanduser("~/controls/ros2_ws/src"))
    p.add_argument("--bundle", default=os.path.expanduser("~/sonic/gear-sonic-v1.1"))
    p.add_argument("--desc", default=os.path.expanduser(f"~/humanoid-urdf/{ROBOT}"))
    p.add_argument("--mode", choices=("latent", "stand"), default="latent")
    a = p.parse_args()
    src = Path(a.controls)
    sys.path[:0] = [str(src / "body/ethrc_policy_core"), str(src / "contracts/ethrc_ssot"), str(src / "sim/ethrc_sim"), str(HERE)]
    import mujoco
    import ethrc_sim.unitree_plant as up
    from ethrc_policy_core.robot_state import RobotState
    from ethrc_policy_core.sonic.runtime import LatentInput, PlannerInput, Reference, SonicRuntime

    rec = np.load(a.episode)
    meta = json.loads(a.episode.with_suffix(".json").read_text())
    desc = Path(a.desc)
    act = desc / "actuators.yaml"
    plant = up.UnitreePlant(desc / f"{ROBOT}_description" / f"{ROBOT}.xml", act,
                            up.ImuNames("imu_in_pelvis", "imu-pelvis-angular-velocity", "imu-pelvis-linear-acceleration"),
                            "free", timestep=0.005, environment="empty")
    rt = SonicRuntime(Path(a.bundle), actuators=str(act), providers=["CPUExecutionProvider"])
    bj = {j.name: j for j in rt.bundle.joints}
    names = rt.joint_names
    kp = np.array([bj[n].stiffness_nm_per_rad for n in names])
    kd = np.array([bj[n].damping_nm_s_per_rad for n in names])
    target = np.array([bj[n].default_position_rad for n in names])
    motors = {m.joint: m for m in plant.motors}
    data = plant.data
    plant.pose(dict(zip(names, target)))
    plant.lift(0.0)
    mujoco.mj_forward(plant.model, data)
    every = round(rt.bundle.control_frequency_hz / rt.bundle.planner.planner_frequency_hz)
    space = getattr(rt.bundle, "latent_space", None)
    space_id = getattr(space, "space_id", "sonic.nvidia.com/v1.1")
    print("latent space", space_id, "token dim", rec["token"].shape)

    def state(t_ns):
        imu = plant.imu()
        return RobotState({n: float(data.qpos[motors[n].qpos]) for n in names},
                          {n: float(data.qvel[motors[n].dof]) for n in names},
                          tuple(float(v) for v in imu.quaternion), tuple(float(v) for v in imu.gyroscope), t_ns)

    rt.reset(state(0))
    idle = 75
    T = len(rec["token"])
    order = [meta["names_body"].index(n) for n in names]
    errs = []
    for k in range(idle + T):
        t_ns = int(k * 2e7)
        if k < idle or a.mode == "stand":
            rt.set_reference(Reference(k + 1, 10**18, PlannerInput("idle", 0.0)))
            if k % every == 0:
                rt.planner_tick()
        elif k == idle:
            rt.set_reference(Reference(k + 1, 10**18, LatentInput(k, space_id, rec["token"].astype(np.float32))))
        tg = rt.step(state(t_ns), t_ns)
        if tg is not None:
            target = np.array([tg[n] for n in names])
        for _ in range(4):
            q = np.array([data.qpos[motors[n].qpos] for n in names])
            dq = np.array([data.qvel[motors[n].dof] for n in names])
            tau = kp * (target - q) - kd * dq
            req = [0.0] * len(plant.motors)
            for n, tq in zip(names, tau, strict=True):
                req[motors[n].index] = motors[n].sign * float(tq)
            plant.step(req)
        if k >= idle:
            q = np.array([data.qpos[motors[n].qpos] for n in names])
            errs.append(np.abs(q - rec["q_body"][k - idle][order]))
    errs = np.array(errs)
    arm = [names.index(j) for j in ("right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_elbow_joint",
                                     "waist_pitch_joint")]
    for s in (0.25, 0.5, 0.75, 1.0):
        k = int(s * (len(errs) - 1))
        print(f"t={k / 50:5.1f}s mean |q - recorded| {np.degrees(errs[k].mean()):5.1f} deg; right arm + waist pitch "
              f"{np.round(np.degrees(errs[k][arm]), 1).tolist()} deg")
    print("pelvis z end", round(float(data.xpos[plant.root_body][2]), 3))


if __name__ == "__main__":
    main()
