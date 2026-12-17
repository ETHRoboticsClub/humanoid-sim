"""The SONIC tokens that bring the robot from SONIC's idle stand to the stand every demonstration starts in, for
serve.py (assets/entry_tokens.npy, [150, 64]: 3 s at 50 Hz).

On the robot a task starts from the planner's idle: legs nearly straight, torso 6 deg forward, arms hanging. The
demonstrations start from SONIC's default pose (knees bent, torso upright, elbows bent): from the idle stand v9 picked the
bottle in 1 of 6 tries. The tokens are SONIC's own encoding, in MuJoCo, of a 2 s move from the settled idle pose to the
defaults, held 1 s. On the node gpu_setup.sh made:

    ~/venv/bin/python vla/entry_tokens.py [--check]
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROBOT = "g1_29dof_with_hand_rev_1_0"
IDLE_S, MOVE_S, HOLD_S, HZ, DT = 6.0, 2.0, 1.0, 50, 0.005


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=HERE / "assets" / "entry_tokens.npy")
    p.add_argument("--check", action="store_true", help="stream the saved tokens from the idle stand instead, for 5 s")
    p.add_argument("--controls", default=os.path.expanduser("~/controls/ros2_ws/src"))
    p.add_argument("--bundle", default=os.path.expanduser("~/sonic/gear-sonic-v1.1"))
    p.add_argument("--desc", default=os.path.expanduser(f"~/humanoid-urdf/{ROBOT}"))
    a = p.parse_args()
    src = Path(a.controls)
    sys.path[:0] = [str(src / "body/ethrc_policy_core"), str(src / "contracts/ethrc_ssot"),
                    str(src / "contracts/ethrc_control_contract"), str(src / "sim/ethrc_sim")]
    import ethrc_sim.unitree_plant as up
    import mujoco
    from ethrc_policy_core.robot_state import RobotState
    from ethrc_policy_core.sonic import motion as motions
    from ethrc_policy_core.sonic.runtime import LatentInput, PlannerInput, Reference, SonicRuntime, Source

    desc = Path(a.desc)
    runtime = SonicRuntime(Path(a.bundle), actuators=str(desc / "actuators.yaml"), providers=["CPUExecutionProvider"])
    joints = {j.name: j for j in runtime.bundle.joints}
    names = runtime.joint_names
    kp = np.array([joints[n].stiffness_nm_per_rad for n in names])
    kd = np.array([joints[n].damping_nm_s_per_rad for n in names])
    stand = np.array([joints[n].default_position_rad for n in names])
    planner_every = round(runtime.bundle.control_frequency_hz / runtime.bundle.planner.planner_frequency_hz)
    plant = up.UnitreePlant(desc / f"{ROBOT}_description" / f"{ROBOT}.xml", desc / "actuators.yaml",
                            up.ImuNames("imu_in_pelvis", "imu-pelvis-angular-velocity", "imu-pelvis-linear-acceleration"),
                            "free", timestep=DT, environment="empty")
    model, data = plant.model, plant.data
    motor = {m.joint: m for m in plant.motors}
    mujoco.mj_resetData(model, data)
    plant.pose(dict(zip(names, stand)))
    plant.lift(0.0)
    mujoco.mj_forward(model, data)

    def q() -> np.ndarray:
        return np.array([data.qpos[motor[n].qpos] for n in names])

    def dq() -> np.ndarray:
        return np.array([data.qvel[motor[n].dof] for n in names])

    def state(t_ns: int) -> RobotState:
        imu = plant.imu()
        return RobotState(dict(zip(names, map(float, q()))), dict(zip(names, map(float, dq()))),
                          tuple(map(float, imu.quaternion)), tuple(map(float, imu.gyroscope)), t_ns)

    def play(pos: np.ndarray) -> None:
        """A joint motion through SONIC's encoder, as gen_mj.py plays its scripted arm."""
        n = len(pos)
        m = motions.Motion(pos, np.gradient(pos, 1 / HZ, axis=0), np.tile([0.0, 0.0, 0.75], (n, 1)),
                           np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)), name="entry")
        with runtime._lock:
            runtime._source, runtime._seed, runtime._pending = Source.PLANNER, None, (m, 0)
            runtime._plan = motions.Motion.empty(len(names), "planner")
            runtime._motion = motions.Motion.empty(len(names))
            runtime._request_mode, runtime._command_mode_id = "scripted", runtime._mode_ids["joints"]
            runtime._reinitialize_heading = True

    runtime.reset(state(0))
    target, tokens = stand.copy(), []
    idle, frames = int(IDLE_S * HZ), int((MOVE_S + HOLD_S) * HZ)
    for k in range(idle + (5 * HZ if a.check else frames)):
        t_ns = int(k * 1e9 / HZ)
        if k < idle:
            runtime.set_reference(Reference(k + 1, 10**18, PlannerInput("idle", 0.0)))
            if k % planner_every == 0:
                runtime.planner_tick()
        elif k == idle and a.check:
            saved = np.load(a.out).astype(np.float32)
            saved = np.concatenate([saved, np.repeat(saved[-1:], 5 * HZ, 0)])
            runtime.set_reference(Reference(k + 1, 10**18, LatentInput(k, "sonic.nvidia.com/v1.1", saved)))
        elif k == idle:
            s = np.clip(np.arange(frames + 60) / (MOVE_S * HZ), 0.0, 1.0)[:, None]
            play(q() + (stand - q()) * (10 * s**3 - 15 * s**4 + 6 * s**5))
        got = runtime.step(state(t_ns), t_ns)
        if got is not None:
            target = np.array([got[n] for n in names])
        if k >= idle:
            tokens.append(runtime._token.copy())
        for _ in range(round(1 / HZ / DT)):
            tau = kp * (target - q()) - kd * dq()
            request = [0.0] * len(plant.motors)
            for n, x in zip(names, tau, strict=True):
                request[motor[n].index] = motor[n].sign * float(x)
            plant.step(request, {})
        if k >= idle - 1 and (k + 1 - idle) % (HZ // 2) == 0:
            off = np.degrees(np.abs(q() - stand))
            print(f"{(k + 1 - idle) / HZ:4.1f} s: joints off the defaults {off.mean():.1f} deg (mean), {off.max():.1f} (most,"
                  f" {names[int(off.argmax())]}); pelvis {data.body('pelvis').xpos.round(3).tolist()}, torso pitch"
                  f" {math.degrees(math.asin(-data.body('torso_link').xmat[6])):+.1f} deg", flush=True)
    if not a.check:
        np.save(a.out, np.array(tokens, dtype=np.float16))
        print("wrote", a.out, np.shape(tokens), "largest", np.abs(tokens).max())


if __name__ == "__main__":
    main()
