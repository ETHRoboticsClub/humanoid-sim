"""The ZED's left eye for gen_mj.py's episodes: the filmed room's splat with the task's objects moved where the physics
put them (the others taken out, the table under them filled: splat_scene.py), the G1 drawn as small flat Gaussians on its
visual meshes (robot_points.py) posed from the recorded bodies, seen through the lab unit's ZED Mini (equidistant fisheye,
its factory calibration, HD720 halved to 640 x 360) on top of the head tilted by the head pitch joint.

The robot's look follows the lab unit (robot_points.py): black Dex3-1 hands, metallic grey arm shells, dark joint
rings, lit by a key light from above, an ambient term and a soft fill from the camera, with a view-dependent highlight
(Blinn-Phong) so the metal reads as metal. Randomized per episode, for what the robot will see: the head pitch (around
the one set on the robot), the camera's place and roll, the image's delay against the joint state (the ZED's latency),
each material's grey level, sheen and tint, the light, the image's gain, offset and contrast per channel, and noise. Writes ep_NNNNN_ego.mp4 (50 fps) beside each
episode and ep_NNNNN_render.json (the draw).

    python vla/render.py EPISODE_DIR [EPISODE_DIR ...] [--head-deg 20] [--only-success] [--observer N]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import splat_scene as ss  # noqa: E402
from camera import rpy, torso_to_camera  # noqa: E402

D = ss.D
OWNER = {n: i for i, n in enumerate(ss.NAMES)}
TASK_OBJECTS = {"pick": ("thermos", "basket"), "push_basket": ("basket",)}
# the lab unit's left eye (humanoid-sim sensors/rigs.py, SN19945568) at HD720, halved
FX, FY, CX, CY = 771.4 / 2, 771.14 / 2, 629.115 / 2, 353.0685 / 2
K4 = np.array([-0.0358597, 0.0185157, -0.00496448, 0.00194007])
W, H = 640, 360
UP = 2  # the ZED image is rendered at twice its size and area-averaged down, as the camera halves its HD720 frames
OW, OH = 960, 540  # the observer's videos
OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # optical axes in the camera frame's


def quat_R(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.moveaxis(np.asarray(q, float), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def fisheye_maps(cw: int, ch: int, f: float, up: int = 1):
    """For each pixel of the fisheye at up times its size, where it is in a centred pinhole render of focal f and size
    cw x ch."""
    import cv2

    u, v = np.meshgrid((np.arange(W * up) + 0.5) / up - 0.5, (np.arange(H * up) + 0.5) / up - 0.5)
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


# The materials' ranges (albedo, highlight strength, shininess) around the lab unit's look; LOOK_MID is their middle,
# for the evaluation's renders.
MATERIAL_RANGES = {"hand": ((0.025, 0.08), (0.02, 0.10), (6.0, 24.0)), "metal": ((0.38, 0.62), (0.15, 0.50), (12.0, 48.0)),
                   "dark": ((0.05, 0.14), (0.03, 0.12), (8.0, 30.0))}


def draw_look(rng) -> dict:
    """One episode's robot look and light (plain floats, for the render's json)."""
    look = {}
    for name, (alb, spec, shin) in MATERIAL_RANGES.items():
        g = rng.uniform(*alb)
        look[name] = dict(albedo=(g * rng.uniform(0.97, 1.03, 3)).round(4).tolist(), spec=round(rng.uniform(*spec), 3),
                          shin=round(rng.uniform(*shin), 1))
    L = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), 1.0])
    look.update(light=(L / np.linalg.norm(L)).round(4).tolist(), ambient=round(rng.uniform(0.35, 0.55), 3),
                key=round(rng.uniform(0.45, 0.75), 3), fill=round(rng.uniform(0.0, 0.2), 3))
    return look


LOOK_MID = {n: dict(albedo=[sum(a) / 2] * 3, spec=sum(s) / 2, shin=sum(h) / 2) for n, (a, s, h) in MATERIAL_RANGES.items()}
LOOK_MID.update(light=[0.0, 0.0, 1.0], ambient=0.45, key=0.6, fill=0.1)


class Robot:
    def __init__(self, path: Path):
        r = np.load(path)
        t = lambda a: torch.tensor(a, device=D, dtype=torch.float32)  # noqa: E731
        self.p, self.n = t(r["points"]), t(r["normals"])
        self.mat = torch.tensor(r["material"].astype(np.int64), device=D)
        self.size = t(r["size"]) * 1.25
        self.names = [str(n) for n in r["materials"]]
        self.body = list(r["body"])

    def gaussians(self, Rb, tb, room_from_robot, look: dict, eye):
        """Rb [N,3,3], tb [N,3] per sample (its body's pose, robot frame), look (draw_look), eye the camera's place
        (room) -> Gaussians in the room."""
        Rr = torch.tensor(room_from_robot[:3, :3], device=D, dtype=torch.float32)
        tr = torch.tensor(room_from_robot[:3, 3], device=D, dtype=torch.float32)
        P = torch.einsum("nij,nj->ni", Rb, self.p) + tb
        N = torch.einsum("nij,nj->ni", Rb, self.n)
        P, N = P @ Rr.T + tr, N @ Rr.T
        Vd = torch.nn.functional.normalize(torch.as_tensor(eye, device=D, dtype=torch.float32) - P, dim=1)
        N = torch.where(((N * Vd).sum(1) < 0)[:, None], -N, N)  # lit from the side the camera sees
        L = torch.tensor(look["light"], device=D, dtype=torch.float32)
        H = torch.nn.functional.normalize(L + Vd, dim=1)
        albedo = torch.tensor([look[n]["albedo"] for n in self.names], device=D, dtype=torch.float32)[self.mat]
        spec = torch.tensor([look[n]["spec"] for n in self.names], device=D, dtype=torch.float32)[self.mat]
        shin = torch.tensor([look[n]["shin"] for n in self.names], device=D, dtype=torch.float32)[self.mat]
        lit = look["ambient"] + look["key"] * (N @ L).clamp(min=0) + look["fill"] * (N * Vd).sum(1).clamp(min=0)
        hl = spec * (N * H).sum(1).clamp(min=0) ** shin
        # metal's highlight takes its own colour; the plastics' stays white
        tint = torch.where((self.mat == self.names.index("metal"))[:, None], albedo / albedo.mean(1, keepdim=True),
                           torch.ones_like(albedo))
        rgb = (albedo * lit[:, None] + hl[:, None] * tint).clamp(0, 1)
        q = torch.stack([1 + N[:, 2], -N[:, 1], N[:, 0], torch.zeros_like(N[:, 0])], 1)
        bad = q[:, 0] < 1e-5
        q[bad] = torch.tensor([0.0, 1.0, 0.0, 0.0], device=D)
        q = torch.nn.functional.normalize(q, dim=1)
        S = torch.stack([self.size, self.size, self.size * 0.15], 1)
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
        f = FX * UP
        self.cw, self.ch = 1120 * UP, 760 * UP
        self.mx, self.my, _ = fisheye_maps(self.cw, self.ch, f, UP)
        self.Kc = torch.tensor([[f, 0, self.cw / 2], [0, f, self.ch / 2], [0, 0, 1]], device=D, dtype=torch.float32)
        self.Ko = ss.cam(OW, OH, 62)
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
        robot_look = look.get("robot", LOOK_MID)
        if observer:
            eye = (rfr @ np.array([-0.75, -1.05, 1.55, 1.0]))[:3]
            To = ss.look(eye, (rfr @ np.array([0.45, 0.05, 0.85, 1.0]))[:3])
            extra = self.robot.gaussians(Rb[sel], tb[sel], rfr, robot_look, eye)
            io, _, _ = self.scene.render(To, self.Ko, OW, OH, R, t, hide=hide, extra=extra, mode="RGB")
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
        extra = self.robot.gaussians(Rb[sel], tb[sel], rfr, robot_look, Twc[:3, 3])
        im, _, _ = self.scene.render(torch.tensor(Twc, device=D, dtype=torch.float32), self.Kc, self.cw, self.ch, R, t,
                                     hide=hide, extra=extra, mode="RGB")
        im = self.cv2.remap(im.cpu().numpy(), self.mx, self.my, self.cv2.INTER_LINEAR,
                            borderMode=self.cv2.BORDER_CONSTANT)
        im = self.cv2.resize(im, (W, H), interpolation=self.cv2.INTER_AREA)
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
    p.add_argument("--stride", type=int, default=2, help="render every stride-th tick, each frame held for stride ticks "
                   "(2: 25 Hz images, the ZED gives 30)")
    p.add_argument("--shard", default="0/1", help="i/n: this process renders every n-th episode from the i-th")
    a = p.parse_args()
    import cv2
    import imageio.v2 as imageio

    cfg = json.loads((a.assets / "scene.json").read_text())
    urdf = a.assets / "g1.urdf"
    scene = ss.Scene()
    robot = Robot(a.assets / "robot_points.npz")
    f = FX * UP
    cw, ch = 1120 * UP, 760 * UP
    mx, my, _ = fisheye_maps(cw, ch, f, UP)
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
        look = draw_look(rng)
        draw = dict(head_deg=round(math.degrees(head), 2), cam_roll_deg=round(math.degrees(cam_roll), 2),
                    cam_shift_m=cam_shift.round(4).tolist(), image_delay_ticks=delay, gain=gain.round(3).tolist(),
                    offset=offset.round(3).tolist(), contrast=round(contrast, 3), noise=round(noise, 4),
                    robot=look)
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
            obs = imageio.get_writer(epj.with_name(epj.stem + "_observer.mp4"), fps=50 / a.stride, codec="libx264", macro_block_size=8,
                                     ffmpeg_params=["-crf", "22", "-pix_fmt", "yuv420p", "-preset", "fast"])
            Ko = ss.cam(OW, OH, 62)
            # behind the robot's right shoulder, where the phone filmed from, looking at the table
            eye_o = (rfr @ np.array([-0.75, -1.05, 1.55, 1.0]))[:3]
            To = ss.look(eye_o, (rfr @ np.array([0.45, 0.05, 0.85, 1.0]))[:3])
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
            Tt = np.eye(4)
            Tt[:3, :3] = quat_R(d["bodies"][j, torso, 3:])
            Tt[:3, 3] = d["bodies"][j, torso, :3]
            Tc = rfr @ Tt @ T_tc @ Rroll
            Tc[:3, 3] += Tc[:3, :3] @ cam_shift
            Twc = np.eye(4)
            Twc[:3, :3] = Tc[:3, :3] @ OPTICAL
            Twc[:3, 3] = Tc[:3, 3]
            extra = robot.gaussians(Rall[j][sel], B[j, sel, :3], rfr, look, Twc[:3, 3])
            if rgb_static is None:
                eye = torch.tensor(Twc[:3, 3], device=D, dtype=torch.float32)
                rgb_static = scene.sh_rgb(torch.nn.functional.normalize(scene.P - eye, dim=1))
            im, _, _ = scene.render(torch.tensor(Twc, device=D, dtype=torch.float32), Kc, cw, ch, R, t, hide=hide,
                                    rgb=rgb_static, extra=extra, mode="RGB")
            im = im.cpu().numpy()
            im = cv2.remap(im, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
            im = ((im - 0.5) * contrast + 0.5) * gain + offset
            im = im + rng.normal(0.0, noise, im.shape)
            last = (np.clip(im, 0, 1) * 255).astype(np.uint8)
            writer.append_data(last)
            if obs is not None:
                extra_o = robot.gaussians(Rall[j][sel], B[j, sel, :3], rfr, look, eye_o)
                io, _, _ = scene.render(To, Ko, OW, OH, R, t, hide=hide, extra=extra_o, mode="RGB")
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
