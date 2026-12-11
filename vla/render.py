"""The ZED's left eye for gen_mj.py's episodes: the filmed room's splat with the task's objects moved where the physics
put them (the others taken out, the table under them filled: splat_scene.py), the G1 drawn as small flat Gaussians on its
visual meshes (robot_points.py) posed from the recorded bodies, seen through the lab unit's ZED Mini (equidistant fisheye,
its factory calibration, HD720 halved to 640 x 360) on top of the head tilted by the head pitch joint.

Randomized per episode, for what the robot will see: the head pitch (around the one set on the robot), the camera's
place and roll, the image's delay against the joint state (the ZED's latency), the light on the robot, the robot's
colours, the image's gain, offset and contrast per channel, and noise. Writes ep_NNNNN_ego.mp4 (50 fps) beside each
episode and ep_NNNNN_render.json (the draw).

    python vla/render.py EPISODE_DIR [EPISODE_DIR ...] [--head-deg 20] [--only-success] [--observer N]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import splat_scene as ss  # noqa: E402

D = ss.D
OWNER = {n: i for i, n in enumerate(ss.NAMES)}
TASK_OBJECTS = {"pick": ("thermos", "basket"), "push": ("glue",)}
# the lab unit's left eye (humanoid-sim sensors/rigs.py, SN19945568) at HD720, halved
FX, FY, CX, CY = 771.4 / 2, 771.14 / 2, 629.115 / 2, 353.0685 / 2
K4 = np.array([-0.0358597, 0.0185157, -0.00496448, 0.00194007])
W, H = 640, 360
OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # optical axes in the camera frame's


def rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def joint_T(urdf: Path, name: str) -> np.ndarray:
    j = next(j for j in ET.parse(urdf).getroot().findall("joint") if j.get("name") == name)
    o = j.find("origin")
    T = np.eye(4)
    T[:3, :3] = rpy(*[float(v) for v in o.get("rpy", "0 0 0").split()])
    T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
    return T


def torso_to_camera(urdf: Path, head_rad: float) -> np.ndarray:
    """camera0_camera in torso_link's frame with the head pitched by head_rad (the camera mount's joints at zero)."""
    Ry = np.eye(4)
    Ry[:3, :3] = rpy(0.0, head_rad, 0.0)
    return joint_T(urdf, "head_pitch_joint") @ Ry @ joint_T(urdf, "camera0_pitch_joint") @ joint_T(urdf, "camera0_roll_joint")


def quat_R(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.moveaxis(np.asarray(q, float), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def fisheye_maps(cw: int, ch: int, f: float):
    """For each output pixel of the fisheye, where it is in a centred pinhole render of focal f and size cw x ch."""
    import cv2

    u, v = np.meshgrid(np.arange(W) + 0.0, np.arange(H) + 0.0)
    x, y = (u - CX) / FX, (v - CY) / FY
    td = np.hypot(x, y)
    th = td.copy()
    for _ in range(12):  # theta_d = theta (1 + k1 t^2 + k2 t^4 + k3 t^6 + k4 t^8), solved for theta
        t2 = th * th
        fth = th * (1 + K4[0] * t2 + K4[1] * t2**2 + K4[2] * t2**3 + K4[3] * t2**4) - td
        dfth = 1 + 3 * K4[0] * t2 + 5 * K4[1] * t2**2 + 7 * K4[2] * t2**3 + 9 * K4[3] * t2**4
        th = th - fth / dfth
    s = np.where(td > 1e-9, np.tan(th) / np.maximum(td, 1e-9), 1.0)
    mx = (x * s * f + cw / 2).astype(np.float32)
    my = (y * s * f + ch / 2).astype(np.float32)
    return mx, my, cv2


class Robot:
    def __init__(self, path: Path):
        r = np.load(path)
        t = lambda a: torch.tensor(a, device=D, dtype=torch.float32)  # noqa: E731
        self.p, self.n, self.rgb = t(r["points"]), t(r["normals"]), t(r["rgb"])
        self.body = list(r["body"])
        self.size = float(r["spacing"]) * 1.3
        # Unitree's two materials: "white" shells (0.7) and "dark" joints and hands (0.2), recoloured per episode
        self.light = (self.rgb.mean(1) > 0.45)[:, None]

    def gaussians(self, Rb, tb, room_from_robot, light, colour, shell, dark):
        """Rb [N,3,3], tb [N,3] per sample (its body's pose, robot frame) -> Gaussians in the room."""
        Rr = torch.tensor(room_from_robot[:3, :3], device=D, dtype=torch.float32)
        tr = torch.tensor(room_from_robot[:3, 3], device=D, dtype=torch.float32)
        P = torch.einsum("nij,nj->ni", Rb, self.p) + tb
        N = torch.einsum("nij,nj->ni", Rb, self.n)
        P, N = P @ Rr.T + tr, N @ Rr.T
        shade = 0.5 + 0.5 * (N @ light).clamp(min=0)[:, None]
        base = torch.where(self.light, shell, dark)
        rgb = (base * colour * shade).clamp(0, 1)
        q = torch.stack([1 + N[:, 2], -N[:, 1], N[:, 0], torch.zeros_like(N[:, 0])], 1)
        bad = q[:, 0] < 1e-5
        q[bad] = torch.tensor([0.0, 1.0, 0.0, 0.0], device=D)
        q = torch.nn.functional.normalize(q, dim=1)
        S = torch.tensor([self.size, self.size, self.size * 0.15], device=D).expand(len(P), 3)
        return [P, q, S.contiguous(), torch.ones(len(P), device=D), rgb]


class ZedView:
    """The scene, the robot and the lens, built once; ``frame`` draws one ZED (or observer) image."""

    def __init__(self, assets: Path):
        import cv2

        self.cv2 = cv2
        self.cfg = json.loads((assets / "scene.json").read_text())
        self.urdf = assets / "g1.urdf"
        self.scene = ss.Scene()
        self.robot = Robot(assets / "robot_points.npz")
        f = FX * 1.0
        self.cw, self.ch = 1120, 760
        self.mx, self.my, _ = fisheye_maps(self.cw, self.ch, f)
        self.Kc = torch.tensor([[f, 0, self.cw / 2], [0, f, self.ch / 2], [0, 0, 1]], device=D, dtype=torch.float32)
        self.Ko = ss.cam(640, 360, 62)
        self._sel = {}

    def frame(self, bodies: np.ndarray, body_names: list, objects: dict, rfr: np.ndarray, task: str, head_rad: float,
              look: dict | None = None, observer: bool = False) -> np.ndarray:
        """bodies [nb, 7] (pos, wxyz; robot frame), objects name -> [7]; uint8 [360, 640, 3] RGB."""
        look = look or {}
        key = tuple(body_names)
        if key not in self._sel:
            self._sel[key] = torch.tensor([body_names.index(b) for b in self.robot.body], device=D)
        sel = self._sel[key]
        R = torch.eye(3, device=D).repeat(len(ss.NAMES), 1, 1)
        t = torch.zeros(len(ss.NAMES), 3, device=D)
        for n, o in objects.items():
            Rr = rfr[:3, :3] @ quat_R(o[3:])
            pr = rfr[:3, :3] @ o[:3] + rfr[:3, 3]
            R[OWNER[n]] = torch.tensor(Rr, device=D, dtype=torch.float32)
            t[OWNER[n]] = torch.tensor(pr - Rr @ np.array(self.cfg["objects"][n]["filmed_origin_m"]), device=D,
                                       dtype=torch.float32)
        vis = TASK_OBJECTS[task]
        hide = tuple(OWNER[n] for n in ss.NAMES[1:] if n not in vis)
        Rb = torch.tensor(quat_R(bodies[:, 3:]), device=D, dtype=torch.float32)
        tb = torch.tensor(bodies[:, :3], device=D, dtype=torch.float32)
        light = look.get("light", torch.tensor([0.0, 0.0, 1.0], device=D))
        extra = self.robot.gaussians(Rb[sel], tb[sel], rfr, light, look.get("colour", torch.ones(3, device=D)),
                                     look.get("shell", torch.full((3,), 0.7, device=D)),
                                     look.get("dark", torch.full((3,), 0.2, device=D)))
        if observer:
            To = ss.look((rfr @ np.array([-0.75, -1.05, 1.55, 1.0]))[:3], (rfr @ np.array([0.45, 0.05, 0.85, 1.0]))[:3])
            io, _, _ = self.scene.render(To, self.Ko, 640, 360, R, t, hide=hide, extra=extra, mode="RGB")
            return (io.clamp(0, 1) * 255).byte().cpu().numpy()
        torso = body_names.index("torso_link")
        Rroll = np.eye(4)
        Rroll[:3, :3] = rpy(look.get("cam_roll", 0.0), 0.0, 0.0)
        Tt = np.eye(4)
        Tt[:3, :3] = quat_R(bodies[torso, 3:])
        Tt[:3, 3] = bodies[torso, :3]
        Tc = rfr @ Tt @ torso_to_camera(self.urdf, head_rad) @ Rroll
        Tc[:3, 3] += Tc[:3, :3] @ look.get("cam_shift", np.zeros(3))
        Twc = np.eye(4)
        Twc[:3, :3] = Tc[:3, :3] @ OPTICAL
        Twc[:3, 3] = Tc[:3, 3]
        im, _, _ = self.scene.render(torch.tensor(Twc, device=D, dtype=torch.float32), self.Kc, self.cw, self.ch, R, t,
                                     hide=hide, extra=extra, mode="RGB")
        im = self.cv2.remap(im.cpu().numpy(), self.mx, self.my, self.cv2.INTER_LINEAR,
                            borderMode=self.cv2.BORDER_CONSTANT)
        return (np.clip(im, 0, 1) * 255).astype(np.uint8)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("dirs", nargs="+", type=Path)
    p.add_argument("--head-deg", type=float, default=20.0)
    p.add_argument("--head-jitter-deg", type=float, default=3.0)
    p.add_argument("--assets", type=Path, default=HERE / "assets")
    p.add_argument("--only-success", action="store_true")
    p.add_argument("--observer", type=int, default=0, help="episodes that also get a third-person video")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--stride", type=int, default=3, help="render every stride-th tick, each frame held for stride ticks")
    p.add_argument("--shard", default="0/1", help="i/n: this process renders every n-th episode from the i-th")
    a = p.parse_args()
    import cv2
    import imageio.v2 as imageio

    cfg = json.loads((a.assets / "scene.json").read_text())
    urdf = a.assets / "g1.urdf"
    scene = ss.Scene()
    robot = Robot(a.assets / "robot_points.npz")
    f = FX * 1.0
    cw, ch = 1120, 760
    mx, my, _ = fisheye_maps(cw, ch, f)
    Kc = torch.tensor([[f, 0, cw / 2], [0, f, ch / 2], [0, 0, 1]], device=D, dtype=torch.float32)
    eps = sorted(e for d in a.dirs for e in d.rglob("ep_*.json") if not e.name.endswith("_render.json"))
    si, sn = (int(v) for v in a.shard.split("/"))
    eps = eps[si::sn]
    done = 0
    for epj in eps:
        m = json.loads(epj.read_text())
        if a.only_success and not m["success"]:
            continue
        out = epj.with_name(epj.stem + "_ego.mp4")
        if out.exists() and epj.with_name(epj.stem + "_render.json").exists():
            continue
        tmp = epj.with_name(epj.stem + "_ego.part.mp4")
        d = np.load(epj.with_suffix(".npz"))
        rng = np.random.default_rng(abs(hash((str(epj), "render"))) % 2**32)
        head = math.radians(a.head_deg + rng.uniform(-a.head_jitter_deg, a.head_jitter_deg))
        cam_roll = math.radians(rng.uniform(-1.0, 1.0))
        cam_shift = rng.normal(0.0, 0.004, 3)
        delay = int(rng.integers(2, 6))  # ticks of 20 ms: the ZED's 67-100 ms
        gain = rng.uniform(0.92, 1.08, 3)
        offset = rng.uniform(-0.03, 0.03, 3)
        contrast = rng.uniform(0.9, 1.1)
        noise = rng.uniform(0.004, 0.015)
        robot_colour = torch.tensor(rng.uniform(0.95, 1.05, 3), device=D, dtype=torch.float32)
        # until ZED frames of the real arms set them: the shells anywhere from mid grey to white, the dark parts dark
        shell = torch.full((3,), float(rng.uniform(0.45, 0.95)), device=D)
        dark = torch.full((3,), float(rng.uniform(0.06, 0.35)), device=D)
        L = np.array([rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), 1.0])
        light = torch.tensor(L / np.linalg.norm(L), device=D, dtype=torch.float32)
        draw = dict(head_deg=round(math.degrees(head), 2), cam_roll_deg=round(math.degrees(cam_roll), 2),
                    cam_shift_m=cam_shift.round(4).tolist(), image_delay_ticks=delay, gain=gain.round(3).tolist(),
                    offset=offset.round(3).tolist(), contrast=round(contrast, 3), noise=round(noise, 4),
                    robot_colour=robot_colour.cpu().numpy().round(3).tolist(), shell=round(float(shell[0]), 3),
                    dark=round(float(dark[0]), 3))
        rfr = np.array(m["room_from_robot"])
        bodies = m["body_names"]
        sel = torch.tensor([bodies.index(b) for b in robot.body], device=D)
        torso = bodies.index("torso_link")
        T_tc = torso_to_camera(urdf, head)
        Rroll = np.eye(4)
        Rroll[:3, :3] = rpy(cam_roll, 0.0, 0.0)
        vis = TASK_OBJECTS[m["task"]]
        hide = tuple(OWNER[n] for n in ss.NAMES[1:] if n not in vis)
        origin = {n: np.array(cfg["objects"][n]["filmed_origin_m"]) for n in m["objects"]}
        writer = imageio.get_writer(tmp, fps=50, codec="libx264", macro_block_size=8,
                                    ffmpeg_params=["-crf", "20", "-pix_fmt", "yuv420p", "-preset", "fast"])
        obs = None
        if done < a.observer:
            obs = imageio.get_writer(epj.with_name(epj.stem + "_observer.mp4"), fps=50, codec="libx264", macro_block_size=8,
                                     ffmpeg_params=["-crf", "22", "-pix_fmt", "yuv420p", "-preset", "fast"])
            Ko = ss.cam(640, 360, 62)
            # behind the robot's right shoulder, where the phone filmed from, looking at the table
            To = ss.look((rfr @ np.array([-0.75, -1.05, 1.55, 1.0]))[:3], (rfr @ np.array([0.45, 0.05, 0.85, 1.0]))[:3])
        B = torch.tensor(d["bodies"], device=D, dtype=torch.float32)
        rgb_static = None  # the splat's view-dependent colour, evaluated once per episode from where the ZED starts
        Rall = torch.tensor(quat_R(d["bodies"][..., 3:]), device=D, dtype=torch.float32)
        last = None
        for k in range(len(d["t"])):
            if k % a.stride and last is not None:
                writer.append_data(last)
                continue
            j = max(k - delay, 0)
            R = torch.eye(3, device=D).repeat(len(ss.NAMES), 1, 1)
            t = torch.zeros(len(ss.NAMES), 3, device=D)
            for i, n in enumerate(m["objects"]):
                o = d["objects"][j, i]
                Rr = rfr[:3, :3] @ quat_R(o[3:])
                pr = rfr[:3, :3] @ o[:3] + rfr[:3, 3]
                R[OWNER[n]] = torch.tensor(Rr, device=D, dtype=torch.float32)
                t[OWNER[n]] = torch.tensor(pr - Rr @ origin[n], device=D, dtype=torch.float32)
            extra = robot.gaussians(Rall[j][sel], B[j, sel, :3], rfr, light, robot_colour, shell, dark)
            Tt = np.eye(4)
            Tt[:3, :3] = quat_R(d["bodies"][j, torso, 3:])
            Tt[:3, 3] = d["bodies"][j, torso, :3]
            Tc = rfr @ Tt @ T_tc @ Rroll
            Tc[:3, 3] += Tc[:3, :3] @ cam_shift
            Twc = np.eye(4)
            Twc[:3, :3] = Tc[:3, :3] @ OPTICAL
            Twc[:3, 3] = Tc[:3, 3]
            if rgb_static is None:
                eye = torch.tensor(Twc[:3, 3], device=D, dtype=torch.float32)
                rgb_static = scene.sh_rgb(torch.nn.functional.normalize(scene.P - eye, dim=1))
            im, _, _ = scene.render(torch.tensor(Twc, device=D, dtype=torch.float32), Kc, cw, ch, R, t, hide=hide,
                                    rgb=rgb_static, extra=extra, mode="RGB")
            im = im.cpu().numpy()
            im = cv2.remap(im, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            im = ((im - 0.5) * contrast + 0.5) * gain + offset
            im = im + rng.normal(0.0, noise, im.shape)
            last = (np.clip(im, 0, 1) * 255).astype(np.uint8)
            writer.append_data(last)
            if obs is not None:
                io, _, _ = scene.render(To, Ko, 640, 360, R, t, hide=hide, extra=extra, mode="RGB")
                obs.append_data((io.clamp(0, 1) * 255).byte().cpu().numpy())
        writer.close()
        tmp.rename(out)
        if obs is not None:
            obs.close()
        epj.with_name(epj.stem + "_render.json").write_text(json.dumps(draw, indent=1))
        done += 1
        print("RENDERED", epj, len(d["t"]), "frames", flush=True)
        if a.limit and done >= a.limit:
            break


if __name__ == "__main__":
    main()
