"""A thing's own Gaussian splat, trained on the phone video's frames inside its SAM2 masks, for splat_scene.py.

The room's splat is optimised against the video, so it looks real; a thing drawn from its fitted mesh (thermos_bake.py's
coloured samples) does not: flat discs on a perfect surface, no texture finer than the samples, no real sheen. Here the
thing's Gaussians start from those samples and are optimised like the room's: every train frame of the video that sees the thing, cropped to
it, the render composited over a random colour and compared with the frame composited over the same colour through the
thing's mask (so the render must be opaque exactly where the mask is). Pixels inside the thing's outline that its mask
leaves out (something in front of it in that frame) do not count. The Gaussians stay within a few millimetres of where
they started (the shape the physics uses), and each frame gets its own colour gain and offset (the phone's exposure),
which is dropped afterwards. A Gaussian no frame saw straight on goes back to where it started (the bake's smooth
colours, not the streaks it learnt edge-on at the outline), and spin_deg says how far the thing's look may be turned
about its axis so that the robot's camera, looking along +x, faces the side the video saw (render.py, eval_mj.py).

    python3 vla/object_splat.py --data ROOM_DIR --object OBJECT_DIR --init vla/assets/thermos_points.npz \
        --out vla/assets/thermos_splat.npz --check CHECK.png       (in real2sim/splat's gsplat image, on a GPU)
ROOM_DIR: real2sim's room (frames.json, images/); OBJECT_DIR: the thing's masks/ (and usd/prop.json for the thermos).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization

D = "cuda"
C0 = 0.28209479177387814


def quat_from_normals(N: np.ndarray) -> np.ndarray:
    q = np.zeros((len(N), 4))
    q[:, 0], q[:, 1], q[:, 2] = 1 + N[:, 2], -N[:, 1], N[:, 0]
    bad = q[:, 0] < 1e-5
    q[bad] = [0, 1, 0, 0]
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def init_from_points(path: Path, origin: np.ndarray, scale_m: float) -> dict:
    """thermos_bake.py's samples: discs on the fitted surface, its colours and its degree-2 view model."""
    z = np.load(path)
    n = len(z["pts"])
    N = z["normals"].astype(np.float32)
    N = N * np.where(((z["pts"] - z["pts"].mean(0)) * N).sum(1) < 0, -1.0, 1.0)[:, None].astype(np.float32)  # outwards
    sh = np.zeros((n, 15, 3), np.float32)
    if "sh" in z:
        sh[:, :8, :] = z["sh"][:, :, None]
    return dict(normals=N, means=z["pts"].astype(np.float32) + origin.astype(np.float32),
                scales=np.log(np.tile([scale_m, scale_m, scale_m * 0.2], (n, 1))).astype(np.float32),
                quats=quat_from_normals(N.astype(np.float64)).astype(np.float32),
                opacities=np.full(n, 5.0, np.float32), sh0=((z["rgb"] - 0.5) / C0).astype(np.float32), shN=sh)


class Views:
    def __init__(self, data: Path, obj: Path, split: str, means: np.ndarray, margin: int = 32, min_px: int = 400):
        fj = json.loads((data / "frames.json").read_text())
        c = fj["camera"]
        self.K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1.0]])
        W, H = int(c["width"]), int(c["height"])
        self.items = []
        for f in fj["frames"]:
            mp = obj / "masks" / (Path(f["file"]).stem + ".png")
            if f["split"] != split or not mp.exists():
                continue
            T_wc = np.array(f["T_world_camera"], float)
            T_cw = np.linalg.inv(T_wc)
            q = means @ T_cw[:3, :3].T + T_cw[:3, 3]
            if (q[:, 2] < 0.05).any():
                continue
            uv = q[:, :2] / q[:, 2:3] * [self.K[0, 0], self.K[1, 1]] + [self.K[0, 2], self.K[1, 2]]
            x0, y0 = np.floor(uv.min(0)).astype(int) - margin
            x1, y1 = np.ceil(uv.max(0)).astype(int) + margin
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
            if (x1 - x0) * (y1 - y0) < min_px * 4 or x1 - x0 < 24 or y1 - y0 < 24:
                continue
            m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if (m.shape[1], m.shape[0]) != (W, H):
                m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
            m = m[y0:y1, x0:x1].astype(np.float32) / 255
            if (m > 0.5).sum() < min_px:
                continue
            img = cv2.cvtColor(cv2.imread(str(data / f["file"])), cv2.COLOR_BGR2RGB)[y0:y1, x0:x1].astype(np.float32) / 255
            Kc = self.K.copy()
            Kc[0, 2] -= x0
            Kc[1, 2] -= y0
            self.items.append(dict(file=f["file"], viewmat=torch.tensor(T_cw, device=D, dtype=torch.float32),
                                   K=torch.tensor(Kc, device=D, dtype=torch.float32), W=x1 - x0, H=y1 - y0,
                                   img=torch.tensor(img, device=D), mask=torch.tensor(m, device=D), box=(x0, y0, x1, y1)))

    def __len__(self):
        return len(self.items)


class Splat(torch.nn.Module):
    def __init__(self, g: dict, max_offset_m: float, max_scale_m: float = 0.006):
        super().__init__()
        self.max_log_scale = math.log(max_scale_m)  # no Gaussian grows past this
        t = lambda a: torch.tensor(a, device=D, dtype=torch.float32)
        self.base = t(g["means"])
        self.offset = torch.nn.Parameter(torch.zeros_like(self.base))
        self.scales = torch.nn.Parameter(t(g["scales"]))
        self.quats = torch.nn.Parameter(t(g["quats"]))
        self.opacities = torch.nn.Parameter(t(g["opacities"]))
        self.sh0 = torch.nn.Parameter(t(g["sh0"]))
        self.shN = torch.nn.Parameter(t(g["shN"]))
        self.max_offset = max_offset_m
        self.normals = t(g["normals"]) if "normals" in g else None

    def render(self, v: dict, sh_degree: int = 3):
        colors = torch.cat([self.sh0[:, None], self.shN], 1)
        out, alpha, _ = rasterization(self.base + self.offset, F.normalize(self.quats, dim=1),
                                      torch.exp(self.scales.clamp(max=self.max_log_scale)), torch.sigmoid(self.opacities),
                                      colors, v["viewmat"][None], v["K"][None], v["W"], v["H"], sh_degree=sh_degree,
                                      near_plane=0.05, packed=False, rasterize_mode="antialiased")
        return out[0].clamp(0, 1), alpha[0, ..., 0]

    def export(self) -> dict:
        with torch.no_grad():
            return dict(means=(self.base + self.offset).cpu().numpy(), scales=self.scales.clamp(max=self.max_log_scale).cpu().numpy(),
                        quats=F.normalize(self.quats, dim=1).cpu().numpy(), opacities=self.opacities.cpu().numpy(),
                        sh0=self.sh0.cpu().numpy(), shN=self.shN.cpu().numpy())


def weights(model: Splat, views: Views, occl_erode_px: int, edge_px: int):
    """Per view: 0 where the thing's start covers the pixel but its mask does not, well inside its outline (something
    stands in front of it in that frame), and within edge_px of the mask's edge (SAM2's edge takes in a little of what
    is behind: the Gaussians at the outline learn it and show it as streaks when they face the camera), 1 elsewhere."""
    with torch.no_grad():
        for v in views.items:
            _, a = model.render(v, 0)
            sil = (a > 0.5).cpu().numpy().astype(np.uint8)
            inner = cv2.erode(sil, np.ones((2 * occl_erode_px + 1,) * 2, np.uint8))
            m0 = (v["mask"] > 0.5).cpu().numpy().astype(np.uint8)
            m = cv2.dilate(m0, np.ones((5, 5), np.uint8))
            k = np.ones((2 * edge_px + 1,) * 2, np.uint8)
            band = cv2.dilate(m0, k) - cv2.erode(m0, k) if edge_px > 0 else np.zeros_like(m0)
            v["w"] = torch.tensor(1.0 - ((inner & (1 - m)) | band), device=D, dtype=torch.float32)


def frontal_views(model, views, min_facing=0.5):
    """Per Gaussian: how many frames see it straight on (its surface facing the camera by more than min_facing, and
    inside the frame's mask)."""
    P, N = model.base, model.normals
    cnt = torch.zeros(len(P), device=D)
    with torch.no_grad():
        for v in views.items:
            T = v["viewmat"]
            eye = torch.linalg.inv(T)[:3, 3]
            fac = (N * F.normalize(eye - P, dim=1)).sum(1)
            q = P @ T[:3, :3].T + T[:3, 3]
            uv = (q[:, :2] / q[:, 2:3]) * torch.stack([v["K"][0, 0], v["K"][1, 1]]) + torch.stack([v["K"][0, 2], v["K"][1, 2]])
            u, w = uv[:, 0].round().long(), uv[:, 1].round().long()
            ok = (u >= 0) & (u < v["W"]) & (w >= 0) & (w < v["H"]) & (fac > min_facing)
            m = torch.zeros_like(ok)
            m[ok] = v["mask"][w[ok], u[ok]] > 0.5
            cnt += m.float()
    return cnt


def seen_arc(model, cnt, origin, min_views=3, bin_deg=15, keep=0.6):
    """The thing's side (azimuth about its vertical axis through origin, room frame) that min_views frames see straight
    on: the largest run of bins where most of the side's Gaussians are."""
    P, N = model.base, model.normals
    side = (N[:, 2].abs() < 0.5).cpu().numpy()
    az = np.degrees(np.arctan2(P[:, 1].cpu().numpy() - origin[1], P[:, 0].cpu().numpy() - origin[0])) % 360
    seen = (cnt >= min_views).cpu().numpy()
    nb = 360 // bin_deg
    frac = np.array([seen[side & (az >= b * bin_deg) & (az < (b + 1) * bin_deg)].mean() for b in range(nb)])
    good = frac >= keep
    if good.all():
        return [-180.0, 180.0], frac
    if not good.any():
        return None, frac
    s = int(np.flatnonzero(~good)[0])  # walk round from a bad bin: the longest run of good ones
    best, cur, start = (0, 0), 0, 0
    for i in range(1, nb + 1):
        b = (s + i) % nb
        if good[b]:
            start = b if cur == 0 else start
            cur += 1
            if cur > best[0]:
                best = (cur, start)
        else:
            cur = 0
    lo = best[1] * bin_deg
    return [float(lo), float(lo + best[0] * bin_deg)], frac


def ssim_loss(a, b):
    try:
        from fused_ssim import fused_ssim
        return 1 - fused_ssim(a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None], padding="valid")
    except Exception:  # noqa: BLE001
        return torch.zeros((), device=a.device)


def psnr_in_mask(model, views, affine=None):
    vals = []
    with torch.no_grad():
        for v in views.items:
            rgb, a = model.render(v)
            m = (v["mask"] > 0.5) & (v.get("w", torch.ones_like(v["mask"])) > 0.5)
            if m.sum() < 50:
                continue
            mse = ((rgb + (1 - a)[..., None] * v["img"] - v["img"])[m] ** 2).mean()
            vals.append(float(-10 * torch.log10(mse)))
    return float(np.mean(vals)) if vals else float("nan")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", required=True)
    p.add_argument("--object", required=True)
    p.add_argument("--init", required=True, help="thermos_bake.py's points of the thing (placed at its usd/prop.json position)")
    p.add_argument("--out", required=True)
    p.add_argument("--check")
    p.add_argument("--steps", type=int, default=7000)
    p.add_argument("--max-offset-mm", type=float, default=5.0)

    p.add_argument("--disc-mm", type=float, default=1.1)
    p.add_argument("--occl-erode-px", type=int, default=6)
    p.add_argument("--edge-px", type=int, default=3)
    p.add_argument("--min-seen", type=float, default=3.0,
                   help="a Gaussian fewer frames saw straight on goes back toward its start (all of it below 1)")
    p.add_argument("--spin-margin-deg", type=float, default=60.0,
                   help="the robot's camera sees the thing's side within about this of straight on")
    p.add_argument("--turntable", help="the trained thing from all round, on grey (PNG)")
    a = p.parse_args()
    data, obj = Path(a.data), Path(a.object)
    origin = np.array(json.loads((obj / "usd/prop.json").read_text())["position_m"], float)
    g = init_from_points(Path(a.init), origin, a.disc_mm / 1000)
    model = Splat(g, a.max_offset_mm / 1000)
    train, test = Views(data, obj, "train", g["means"]), Views(data, obj, "test", g["means"])
    print(f"gaussians {len(g['means'])}  views: train {len(train)}  test {len(test)}", flush=True)
    weights(model, train, a.occl_erode_px, a.edge_px)
    weights(model, test, a.occl_erode_px, 0)
    start = Splat(g, a.max_offset_mm / 1000)
    p0 = psnr_in_mask(start, test)
    gain = torch.nn.Parameter(torch.ones(len(train), 3, device=D))
    bias = torch.nn.Parameter(torch.zeros(len(train), 3, device=D))
    opt = torch.optim.Adam([
        dict(params=[model.offset], lr=2e-5), dict(params=[model.scales], lr=5e-3), dict(params=[model.quats], lr=1e-3),
        dict(params=[model.opacities], lr=2.5e-2), dict(params=[model.sh0], lr=2.5e-3),
        dict(params=[model.shN], lr=2.5e-3 / 20), dict(params=[gain, bias], lr=1e-3)], eps=1e-15)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.1 ** (s / a.steps))
    rng = np.random.default_rng(0)
    for step in range(a.steps):
        i = int(rng.integers(len(train)))
        v = train.items[i]
        deg = min(3, step // 1000)
        rgb, al = model.render(v, deg)
        rgb = rgb * gain[i] + bias[i] * al[..., None]
        bg = torch.rand(3, device=D)
        m = v["mask"][..., None]
        pred = rgb + (1 - al)[..., None] * bg
        tgt = v["img"] * m + (1 - m) * bg
        w = v["w"][..., None]
        l1 = (w * (pred - tgt).abs()).sum() / (3 * w.sum())
        loss = 0.8 * l1 + 0.2 * ssim_loss(pred * w, tgt * w)
        off = model.offset.norm(dim=1)
        loss = loss + 1e3 * F.relu(off - model.max_offset).pow(2).mean()
        loss = loss + 1e-2 * ((gain[i] - 1).pow(2).mean() + bias[i].pow(2).mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == a.steps - 1:
            print(f"step {step} loss {float(loss):.4f} l1 {float(l1):.4f} offset p99 {float(torch.quantile(off, 0.99)) * 1000:.2f} mm",
                  flush=True)
    p1 = psnr_in_mask(model, test)
    if model.normals is not None:
        cnt = frontal_views(model, train)
        keep = (cnt.clamp(max=a.min_seen) - 1).clamp(min=0) / max(a.min_seen - 1, 1e-6)  # 0 below 1 frame, 1 from min_seen
        with torch.no_grad():
            for n in ("offset", "scales", "quats", "opacities", "sh0", "shN"):
                x, x0 = getattr(model, n), getattr(start, n)
                x.copy_(x0 + keep.view(-1, *([1] * (x.dim() - 1))) * (x - x0))
        print(f"Gaussians seen straight on by {a.min_seen:g}+ frames: {float((cnt >= a.min_seen).float().mean()):.2f}, "
              f"by none: {float((cnt == 0).float().mean()):.2f} (kept as they started)", flush=True)
        arc, frac = seen_arc(model, cnt, origin)
        p1 = psnr_in_mask(model, test)
    else:
        arc, frac = None, []
    print("seen frontally by 3+ frames, per 15 deg of the side:", " ".join(f"{f:.2f}" for f in frac), flush=True)
    if arc is None:
        spin = [-180.0, 180.0]
    else:  # the camera faces the thing's side at azimuth 180 - spin (it looks along +x); keep that inside the arc
        lo, hi = arc[0] + a.spin_margin_deg, arc[1] - a.spin_margin_deg
        if hi < lo:
            lo = hi = 0.5 * (arc[0] + arc[1])
        spin = [180.0 - hi, 180.0 - lo]
    print(f"seen arc {arc} deg -> spin {spin} deg", flush=True)
    print(f"held-out frames, PSNR inside the mask: start {p0:.2f} dB, trained {p1:.2f} dB", flush=True)
    e = model.export()
    np.savez_compressed(a.out, **{k: v_ for k, v_ in e.items()}, origin=origin, psnr_test=[p0, p1],
                        seen_arc_deg=arc if arc is not None else [-180.0, 180.0], spin_deg=spin,
                        means_are="room frame, where the thing was filmed")
    print("wrote", a.out, flush=True)
    if a.turntable:
        c0 = torch.tensor(g["means"].mean(0), device=D)
        ext = float(np.ptp(g["means"], axis=0).max())
        tiles, rows_ = [], []
        for el, az in [(el, az) for el in (0.6, 1.2) for az in np.linspace(0, 2 * np.pi, 8, endpoint=False)]:
            eye = c0 + 2.2 * ext * torch.tensor([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)], device=D)
            z = F.normalize(c0 - eye, dim=0)
            x = F.normalize(torch.linalg.cross(z, torch.tensor([0.0, 0.0, 1.0], device=D)), dim=0)
            T = torch.eye(4, device=D)
            T[:3, :3] = torch.stack([x, torch.linalg.cross(z, x), z], 1)
            T[:3, 3] = eye
            v = dict(viewmat=torch.linalg.inv(T), K=torch.tensor([[700.0, 0, 160], [0, 700.0, 240], [0, 0, 1]], device=D), W=320, H=480)
            with torch.no_grad():
                r, al = model.render(v)
            im = ((r + (1 - al)[..., None] * 0.5).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            cv2.putText(im, f"az {math.degrees(az):.0f} el {math.degrees(el):.0f}", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 0), 1, cv2.LINE_AA)
            tiles.append(im)
            if len(tiles) == 8:
                rows_.append(np.hstack(tiles))
                tiles = []
        cv2.imwrite(a.turntable, cv2.cvtColor(np.vstack(rows_), cv2.COLOR_RGB2BGR))
        print("wrote", a.turntable, flush=True)
    if a.check:
        rows = []
        order = sorted(range(len(test)), key=lambda k: -float(test.items[k]["mask"].sum()))
        for k in order[:: max(1, len(order) // 5)][:5]:
            v = test.items[k]
            with torch.no_grad():
                r1, a1 = model.render(v)
                r0, a0 = start.render(v)
            img = v["img"]
            tiles = [img, r1 + (1 - a1)[..., None] * img, r0 + (1 - a0)[..., None] * img]
            tiles = [(t.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8) for t in tiles]
            tiles = [cv2.resize(t, (int(320 * t.shape[1] / t.shape[0]), 320), interpolation=cv2.INTER_AREA) for t in tiles]
            for t, s in zip(tiles, ("video " + v["file"][-10:-4], "trained splat", "start")):
                cv2.putText(t, s, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
            rows.append(np.hstack(tiles))
        wmax = max(r.shape[1] for r in rows)
        rows = [np.pad(r, ((0, 0), (0, wmax - r.shape[1]), (0, 0))) for r in rows]
        cv2.imwrite(a.check, cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
        print("wrote", a.check, flush=True)


if __name__ == "__main__":
    main()
