"""The head camera's view for gen_mj.py's episodes: the filmed room's splat with the task's objects moved where the
physics put them (the others taken out, the table under them filled: splat_scene.py), the G1 drawn as small flat Gaussians
on its visual meshes (robot_points.py) posed from the recorded bodies, seen through the lab G1's OAK-D W in the crown
mount SLAM uses (its colour imager, factory calibration, 640 x 400; camera.py) with the head on its measured seat.
The lens sees 127 deg across: the splat is drawn as an equidistant fisheye (gsplat's fisheye camera) and remapped to the
lens. One pinhole render that wide (77 deg to its corners) stretched the Gaussians near its edges into see-through arcs
and a milky veil, like sun on the lens.

v1-v3 used the ZED Mini that the head carried before (equidistant fisheye, 640 x 360) with the head pitched 20 deg down.

The robot's look follows the lab unit (robot_points.py): black Dex3-1 hands, metallic grey arm shells, dark joint
rings, lit by a key light from above, an ambient term and a soft fill from the camera, with a view-dependent highlight
(Blinn-Phong) so the metal reads as metal. Randomized per episode, for what the robot will see: the head pitch (the
seat's and the mount's play), the camera's place and roll, the image's delay against the joint state (the camera's latency),
each material's grey level, sheen and tint, the light, the image's gain, offset and contrast per channel, and noise. Writes ep_NNNNN_ego.mp4 (50 fps) beside each
episode and ep_NNNNN_render.json (the draw).

    python vla/render.py EPISODE_DIR [EPISODE_DIR ...] [--head-deg 0] [--only-success] [--observer N]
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
from scene import thermos_spin_deg  # noqa: E402
import camera_color  # noqa: E402

D = ss.D
OWNER = {n: i for i, n in enumerate(ss.NAMES)}
TASK_OBJECTS = {"pick": ("thermos", "basket"), "push_basket": ("basket",), "lift": ("thermos",)}
# The lab G1's head camera, the OAK-D W in the crown mount (SLAM's camera; camera.py): its colour imager at 640 x 400 as
# Controls' depthai backend streams it (the 1280 x 800 mode resized), with the unit's factory calibration (serial
# 19443010313B604800, humanoid-sim sensors/rigs.py): OpenCV's rational-polynomial lens, 127 deg across.
FX, FY, CX, CY = 283.087462, 282.805448, 325.969479, 198.375709
DIST = np.array([2.8050684928894043, 0.7706795334815979, -0.000120536, -2.0345e-05, 0.01219945028424263,
                 3.1599576473236084, 1.589902639389038, 0.10351193696260452])  # k1 k2 p1 p2 k3 k4 k5 k6
W, H = 640, 400
UP = 2  # rendered at twice its size and area-averaged down, as the camera resizes its 1280 x 800 frames
FE = 300.0  # the equidistant render's focal length (px per radian at the lens' size): finer than the lens' 283 at its centre
OW, OH = 960, 540  # the observer's videos
OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # optical axes in the camera frame's


def yaw_R(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quat_R(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.moveaxis(np.asarray(q, float), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def distort(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV's rational-polynomial lens: normalized pinhole coordinates to normalized image coordinates."""
    k1, k2, p1, p2, k3, k4, k5, k6 = DIST
    r2 = x * x + y * y
    kr = (1 + r2 * (k1 + r2 * (k2 + r2 * k3))) / (1 + r2 * (k4 + r2 * (k5 + r2 * k6)))
    return x * kr + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * kr + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y


def lens_maps(up: int = UP):
    """For each pixel of the lens' image at up times its size, where it is in an equidistant fisheye render (r = f theta,
    f = FE up), that render's size, its camera matrix and its pixels' rays (camera frame, z = 1, for the table's hit test):
    (mx, my, ew, eh, K, rays). The lens is inverted by Newton steps on the radius, then fixed-point steps for its (tiny)
    tangential terms."""
    u, v = np.meshgrid((np.arange(W * up) + 0.5) / up - 0.5, (np.arange(H * up) + 0.5) / up - 0.5)
    xd, yd = (u - CX) / FX, (v - CY) / FY
    x, y = xd.copy(), yd.copy()
    for _ in range(4):
        tx, ty = distort(x, y)
        ex, ey = xd - (tx - x * _kr(x, y)), yd - (ty - y * _kr(x, y))  # the target with the tangential part taken out
        rd = np.hypot(ex, ey)
        r = rd.copy()
        for _ in range(30):  # r kr(r) = rd, increasing over the image (to 75 deg at the corners)
            g = r * _kr_r(r) - rd
            h = 1e-6
            r = np.maximum(r - g / (((r + h) * _kr_r(r + h) - r * _kr_r(r)) / h), 0.0)
        s = np.where(rd > 1e-12, r / np.maximum(rd, 1e-12), 1.0)
        x, y = ex * s, ey * s
    f = FE * up
    th, ph = np.arctan(np.hypot(x, y)), np.arctan2(y, x)
    ex, ey = f * th * np.cos(ph), f * th * np.sin(ph)
    (ew, cx), (eh, cy) = ((int(math.ceil(c.max() - c.min())) + 8, 4.0 - c.min()) for c in (ex, ey))
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    v, u = np.meshgrid(np.arange(eh) + 0.5, np.arange(ew) + 0.5, indexing="ij")
    rt, rp = np.minimum(np.hypot(u - cx, v - cy) / f, math.radians(88.0)), np.arctan2(v - cy, u - cx)
    rays = np.stack([np.tan(rt) * np.cos(rp), np.tan(rt) * np.sin(rp), np.ones_like(rt)], -1).astype(np.float32)
    return (ex + cx).astype(np.float32), (ey + cy).astype(np.float32), ew, eh, K, rays


def _kr_r(r: np.ndarray) -> np.ndarray:
    k1, k2, _, _, k3, k4, k5, k6 = DIST
    r2 = r * r
    return (1 + r2 * (k1 + r2 * (k2 + r2 * k3))) / (1 + r2 * (k4 + r2 * (k5 + r2 * k6)))


def _kr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return _kr_r(np.hypot(x, y))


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


def box_points(size, step: float = 0.004, seed: int = 0):
    """An open cardboard box standing on z = 0, centred on the origin, its long side along x: the points, outward normals
    and shade (the inside darker, more so lower down) of its walls, both faces (the inside one 4 mm in), the walls' top
    edges and the inside of its floor."""
    lx, ly, h = size
    th = 0.004
    P, N, S = [], [], []

    def face(u0, u1, v0, v1, at, axes, normal, shade):
        u, v = np.meshgrid(np.arange(u0 + step / 2, u1, step), np.arange(v0 + step / 2, v1, step))
        p = np.zeros((u.size, 3))
        p[:, axes[0]], p[:, axes[1]], p[:, axes[2]] = u.ravel(), v.ravel(), at
        P.append(p)
        N.append(np.tile(normal, (len(p), 1)))
        S.append(shade(p))

    out = lambda p: np.ones(len(p))  # noqa: E731
    inner = lambda p: 0.55 + 0.25 * p[:, 2] / h  # noqa: E731
    for sgn in (1.0, -1.0):
        face(-ly / 2, ly / 2, 0, h, sgn * lx / 2, (1, 2, 0), (sgn, 0, 0), out)
        face(-ly / 2 + th, ly / 2 - th, th, h, sgn * (lx / 2 - th), (1, 2, 0), (-sgn, 0, 0), inner)
        face(-lx / 2, lx / 2, 0, h, sgn * ly / 2, (0, 2, 1), (0, sgn, 0), out)
        face(-lx / 2 + th, lx / 2 - th, th, h, sgn * (ly / 2 - th), (0, 2, 1), (0, -sgn, 0), inner)
        face(-ly / 2, ly / 2, h - step, h, sgn * (lx / 2 - th / 2), (1, 2, 0), (0, 0, 1), lambda p: 0.95 * out(p))
        face(-lx / 2, lx / 2, h - step, h, sgn * (ly / 2 - th / 2), (0, 2, 1), (0, 0, 1), lambda p: 0.95 * out(p))
    face(-lx / 2 + th, lx / 2 - th, -ly / 2 + th, ly / 2 - th, th, (0, 1, 2), (0, 0, 1), lambda p: 0.55 * out(p))
    P, N, S = np.concatenate(P), np.concatenate(N), np.concatenate(S)
    S = S * np.random.default_rng(seed).normal(1.0, 0.03, len(S))  # the board's grain
    return P, N, S


class ZedView:
    """The scene, the robot and the lens, built once; ``frame`` draws one ZED (or observer) image."""

    def __init__(self, assets: Path):
        import cv2

        self.cv2 = cv2
        self.cfg = json.loads((assets / "scene.json").read_text())
        self.urdf = assets / "g1.urdf"
        self.scene = ss.Scene()
        self.robot = Robot(assets / "robot_points.npz")
        self.mx, self.my, self.ew, self.eh, K, rays = lens_maps()
        self.Kc = torch.tensor(K, device=D, dtype=torch.float32)
        self.rays = torch.tensor(rays, device=D)
        self.Ko = ss.cam(UP * OW, UP * OH, 62)  # the observer too is rendered at twice its size and area-averaged
        self.color = camera_color.load(assets)  # the robot camera's colours from the phone's, if calibrated
        self._sel = {}
        self._box = {}

    def stand_in(self, kind: dict, R, t, eye):
        """ood.py's stand-ins for the basket (look["basket_as"]): kind "paint" (its own shape in another colour), "box" (an
        open box of size [x, y, height] m on the basket's place, in its colour; rgb "basket" = the basket's orange) or
        "hide" (nothing seen; the physics keep the basket). (opacities, extra Gaussians, paint) for Scene.render."""
        s, b = self.scene, OWNER["basket"]
        rgb = kind.get("rgb", "basket")
        if rgb == "basket":
            k = (s.own == b) & (s.op > 0.3)
            rgb = (0.5 + 0.28209 * s.sh[k, 0, :]).clamp(0, 1).median(0).values.tolist()
        if kind["kind"] == "paint":
            return None, None, {b: tuple(rgb)}
        op = torch.where(s.own == b, torch.zeros_like(s.op), s.op)
        if kind["kind"] == "hide":
            return op, None, None
        size = tuple(float(x) for x in kind["size"])
        if size not in self._box:
            rim = np.array(self.cfg["objects"]["basket"]["rim_corners_local"])  # the rim's corners about its middle
            c = rim.mean(0)
            yaw = math.atan2(*(rim[0] - rim[1])[::-1])
            Pl, Nl, Sl = box_points(size)
            Rz = yaw_R(yaw)
            Pf = Pl @ Rz.T + np.array(self.cfg["objects"]["basket"]["filmed_origin_m"]) + np.array([c[0], c[1], 0.0])
            tt = lambda a: torch.tensor(a, device=D, dtype=torch.float32)  # noqa: E731
            self._box[size] = (tt(Pf), tt(Nl @ Rz.T), tt(Sl))
        Pf, Nf, Sh = self._box[size]
        P, Nw = Pf @ R[b].T + t[b], Nf @ R[b].T
        Vd = torch.nn.functional.normalize(torch.as_tensor(eye, device=D, dtype=torch.float32) - P, dim=1)
        lit = 0.62 + 0.25 * Nw[:, 2].clamp(min=0) + 0.25 * (Nw * Vd).sum(1).clamp(min=0)
        col = (torch.tensor(rgb, device=D, dtype=torch.float32) * (Sh * lit)[:, None]).clamp(0, 1)
        q = torch.stack([1 + Nw[:, 2], -Nw[:, 1], Nw[:, 0], torch.zeros_like(Nw[:, 0])], 1)
        bad = q[:, 0] < 1e-5
        q[bad] = torch.tensor([0.0, 1.0, 0.0, 0.0], device=D)
        q = torch.nn.functional.normalize(q, dim=1)
        sz = torch.tensor([0.0028, 0.0028, 0.0004], device=D).expand(len(P), 3).contiguous()
        return op, [P, q, sz, torch.ones(len(P), device=D), col], None

    def frame(self, bodies: np.ndarray, body_names: list, objects: dict, rfr: np.ndarray, task: str, head_rad: float,
              look: dict | None = None, observer: bool = False) -> np.ndarray:
        """bodies [nb, 7] (pos, wxyz; robot frame), objects name -> [7]; uint8 [400, 640, 3] RGB. look: the thermos'
        spin, the robot's look, the camera's roll and shift, and (ood.py) the table's other things to show and their moves
        (room frame, from where they were filmed)."""
        look = look or {}
        key = tuple(body_names)
        if key not in self._sel:
            self._sel[key] = torch.tensor([body_names.index(b) for b in self.robot.body], device=D)
        sel = self._sel[key]
        R = torch.eye(3, device=D).repeat(len(ss.NAMES), 1, 1)
        t = torch.zeros(len(ss.NAMES), 3, device=D)
        spin = look.get("spin", {})  # the thermos turned about its axis (it is round; only its look turns)
        for n, o in objects.items():
            Rr = rfr[:3, :3] @ quat_R(o[3:]) @ yaw_R(math.radians(spin.get(n, 0.0)))
            pr = rfr[:3, :3] @ o[:3] + rfr[:3, 3]
            R[OWNER[n]] = torch.tensor(Rr, device=D, dtype=torch.float32)
            t[OWNER[n]] = torch.tensor(pr - Rr @ np.array(self.cfg["objects"][n]["filmed_origin_m"]), device=D,
                                       dtype=torch.float32)
        for n, d in look.get("move", {}).items():  # the table's other things moved from where they were filmed (ood.py)
            t[OWNER[n]] = torch.tensor([d[0], d[1], 0.0], device=D, dtype=torch.float32)
        vis = TASK_OBJECTS[task] + tuple(look.get("show", ()))
        hide = tuple(OWNER[n] for n in ss.NAMES[1:] if n not in vis)
        if look.get("basket_as", {}).get("kind") == "hide":  # not seen at all, its contact shadow too
            hide = hide + (OWNER["basket"],)
        Rb = torch.tensor(quat_R(bodies[:, 3:]), device=D, dtype=torch.float32)
        tb = torch.tensor(bodies[:, :3], device=D, dtype=torch.float32)
        robot_look = look.get("robot", LOOK_MID)

        def with_stand_in(extra, eye):  # (extra, opacities, paint) with ood.py's stand-in for the basket, if any
            if "basket_as" not in look or OWNER["basket"] in hide:
                return extra, None, None
            op, box, paint = self.stand_in(look["basket_as"], R, t, eye)
            if box is not None:
                extra = [torch.cat([a, b]) for a, b in zip(extra, box)]
            return extra, op, paint

        if observer:
            eye = (rfr @ np.array([-0.75, -1.05, 1.55, 1.0]))[:3]
            To = ss.look(eye, (rfr @ np.array([0.45, 0.05, 0.85, 1.0]))[:3])
            extra, op, paint = with_stand_in(self.robot.gaussians(Rb[sel], tb[sel], rfr, robot_look, eye), eye)
            io, _, _ = self.scene.render(To, self.Ko, UP * OW, UP * OH, R, t, hide=hide, extra=extra, mode="RGB", op=op,
                                         paint=paint)
            io = self.cv2.resize(io.clamp(0, 1).cpu().numpy(), (OW, OH), interpolation=self.cv2.INTER_AREA)
            return (io * 255).astype(np.uint8)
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
        extra, op, paint = with_stand_in(self.robot.gaussians(Rb[sel], tb[sel], rfr, robot_look, Twc[:3, 3]), Twc[:3, 3])
        im, _, _ = self.scene.render(torch.tensor(Twc, device=D, dtype=torch.float32), self.Kc, self.ew, self.eh, R, t,
                                     hide=hide, extra=extra, mode="RGB", cam="fisheye", rays=self.rays, op=op, paint=paint)
        im = self.cv2.remap(im.cpu().numpy(), self.mx, self.my, self.cv2.INTER_LINEAR,
                            borderMode=self.cv2.BORDER_CONSTANT)
        im = self.cv2.resize(im, (W, H), interpolation=self.cv2.INTER_AREA)
        im = camera_color.apply(im, self.color)
        return (np.clip(im, 0, 1) * 255).astype(np.uint8)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("dirs", nargs="+", type=Path)
    p.add_argument("--head-deg", type=float, default=0.0, help="the head's seat pitch (0: as the mount was measured)")
    p.add_argument("--head-jitter-deg", type=float, default=4.0, help="the seat's and the camera mount's play")
    p.add_argument("--assets", type=Path, default=HERE / "assets")
    p.add_argument("--only-success", action="store_true")
    p.add_argument("--observer", type=int, default=0, help="episodes that also get a third-person video")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--stride", type=int, default=2, help="render every stride-th tick, each frame held for stride ticks "
                   "(2: 25 Hz images, the ZED gives 30)")
    p.add_argument("--shard", default="0/1", help="i/n: this process renders every n-th episode from the i-th")
    p.add_argument("--reverse", action="store_true",
                   help="last episode first: a second node takes a shard from its end (episodes rendered are skipped)")
    a = p.parse_args()
    import cv2
    import imageio.v2 as imageio

    cfg = json.loads((a.assets / "scene.json").read_text())
    urdf = a.assets / "g1.urdf"
    scene = ss.Scene()
    robot = Robot(a.assets / "robot_points.npz")
    mx, my, ew, eh, K, rays = lens_maps()
    Kc = torch.tensor(K, device=D, dtype=torch.float32)
    rays = torch.tensor(rays, device=D)
    color = camera_color.load(a.assets)
    print("robot camera colours:", "camera_color.json" if color is not None else "the phone's (no camera_color.json)", flush=True)
    eps = sorted(e for d in a.dirs for e in d.rglob("ep_*.json") if not e.name.endswith("_render.json"))
    si, sn = (int(v) for v in a.shard.split("/"))
    eps = eps[si::sn][::-1] if a.reverse else eps[si::sn]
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
        cam_roll = math.radians(rng.uniform(-2.0, 2.0))  # the mount's roll play
        cam_shift = rng.normal(0.0, 0.004, 3)
        delay = int(rng.integers(1, 4))  # ticks of 20 ms: the OAK's 8-25 ms to the host, and the bridge's own
        gain = rng.uniform(0.92, 1.08, 3)
        offset = rng.uniform(-0.03, 0.03, 3)
        contrast = rng.uniform(0.9, 1.1)
        noise = rng.uniform(0.004, 0.015)
        look = draw_look(rng)
        # the thermos is round, so its look may turn about its axis: the label anywhere within the side the video saw
        # well (object_splat.py's spin_deg; the far side of its trained splat is not)
        spin = {"thermos": thermos_spin_deg(rng, HERE / "assets")} if "thermos" in m["objects"] else {}
        draw = dict(spin_deg={k: round(v, 1) for k, v in spin.items()}, head_deg=round(math.degrees(head), 2), cam_roll_deg=round(math.degrees(cam_roll), 2),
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
            Ko = ss.cam(UP * OW, UP * OH, 62)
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
                Rr = rfr[:3, :3] @ quat_R(o[3:]) @ yaw_R(math.radians(spin.get(n, 0.0)))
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
            eye = torch.tensor(Twc[:3, 3], device=D, dtype=torch.float32)
            if rgb_static is None:
                rgb_static = scene.sh_rgb(torch.nn.functional.normalize(scene.P - eye, dim=1))
            rgb = rgb_static
            if "thermos" in vis:  # the thermos' sheen follows it and the camera (cheap: its own Gaussians only)
                rgb = rgb_static.clone()
                rgb[scene.own == OWNER["thermos"]] = scene.thing_rgb(OWNER["thermos"], R, t, eye)
            im, _, _ = scene.render(torch.tensor(Twc, device=D, dtype=torch.float32), Kc, ew, eh, R, t, hide=hide,
                                    rgb=rgb, extra=extra, mode="RGB", cam="fisheye", rays=rays)
            im = im.cpu().numpy()
            im = cv2.remap(im, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
            im = camera_color.apply(im, color)
            im = ((im - 0.5) * contrast + 0.5) * gain + offset
            im = im + rng.normal(0.0, noise, im.shape)
            last = (np.clip(im, 0, 1) * 255).astype(np.uint8)
            writer.append_data(last)
            if obs is not None:
                extra_o = robot.gaussians(Rall[j][sel], B[j, sel, :3], rfr, look, eye_o)
                io, _, _ = scene.render(To, Ko, UP * OW, UP * OH, R, t, hide=hide, extra=extra_o, mode="RGB")
                io = cv2.resize(io.clamp(0, 1).cpu().numpy(), (OW, OH), interpolation=cv2.INTER_AREA)
                obs.append_data((io * 255).astype(np.uint8))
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
