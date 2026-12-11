"""The thermos' colours from the phone video, for splat_scene.py.

The fitted mesh (objects/thermos/fit/mesh.glb, the turned body real2sim fitted to the video) is sampled as splat_scene
samples it, and every sample takes its colour from the frames that see it: inside the thermos' SAM2 mask (away from
its edge), facing the camera, weighted by how squarely and how sharply the frame sees it, a robust mean that drops what
only a few frames saw (reflections, the basket's orange in the steel band). What no frame sees well (the side to the
wall, the base) takes the median of its height. The mesh's own texture, which splat_scene used before, smeared the
unseen side into streaks and blurred the lid.
  python vla/thermos_bake.py --data ~/Documents/ETHRC/results/real2sim-room/room \
      --object ~/Documents/ETHRC/results/real2sim-room/objects/thermos --out vla/assets/thermos_points.npz \
      [--check P.png] [--turntable Q.png]
Bakes from the train frames only, so --check shows held-out frames: the real crop, the bake with and without its sheen
and the old texture; --turntable shows it from all round.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh


def sample(obj: Path, n: int):
    tm = trimesh.load(obj / "fit/mesh.glb", force="mesh", process=False)
    pts, fi = trimesh.sample.sample_surface(tm, n, seed=0)  # as splat_scene.py
    bary = trimesh.triangles.points_to_barycentric(tm.triangles[fi], pts)
    uv = (tm.visual.uv[tm.faces[fi]] * bary[..., None]).sum(1)
    im = np.asarray(tm.visual.material.baseColorTexture.convert("RGB"), np.float32) / 255
    H, W = im.shape[:2]
    old = im[np.clip(((1 - uv[:, 1]) * H).astype(int), 0, H - 1), np.clip((uv[:, 0] * W).astype(int), 0, W - 1)]
    at = np.array(json.load(open(obj / "usd/prop.json"))["position_m"], float)
    return pts.astype(np.float64), tm.face_normals[fi].astype(np.float64), old, at


def views(data: Path, obj: Path, split: str | None):
    fj = json.loads((data / "frames.json").read_text())
    c = fj["camera"]
    K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1.0]])
    sharp = np.median([f.get("sharpness", 1.0) for f in fj["frames"]])
    out = []
    for f in fj["frames"]:
        mp = obj / "masks" / (Path(f["file"]).stem + ".png")
        if (split and f["split"] != split) or not mp.exists():
            continue
        out.append(dict(file=f["file"], split=f["split"], T_wc=np.array(f["T_world_camera"], float), mask=mp,
                        sharp=min(1.0, f.get("sharpness", sharp) / sharp)))
    return K, (int(c["width"]), int(c["height"])), out


def project(K, T_wc, P):
    T_cw = np.linalg.inv(T_wc)
    q = P @ T_cw[:3, :3].T + T_cw[:3, 3]
    z = q[:, 2]
    uv = q[:, :2] / np.maximum(z, 1e-6)[:, None] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    return uv, z


def bilinear(img, uv):
    x, y = uv[:, 0], uv[:, 1]
    x0, y0 = np.clip(np.floor(x).astype(int), 0, img.shape[1] - 2), np.clip(np.floor(y).astype(int), 0, img.shape[0] - 2)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    im = img.astype(np.float32)
    return (im[y0, x0] * (1 - fx) * (1 - fy) + im[y0, x0 + 1] * fx * (1 - fy) + im[y0 + 1, x0] * (1 - fx) * fy
            + im[y0 + 1, x0 + 1] * fx * fy)


def bake(P, N, K, wh, vs, data: Path, erode_px: int, min_facing: float):
    n, V = len(P), len(vs)
    C = np.zeros((V, n, 3), np.float16)
    Wt = np.zeros((V, n), np.float32)
    for i, v in enumerate(vs):
        img = cv2.cvtColor(cv2.imread(str(data / v["file"])), cv2.COLOR_BGR2RGB)
        m = cv2.imread(str(v["mask"]), cv2.IMREAD_GRAYSCALE)
        if (m.shape[1], m.shape[0]) != wh:
            m = cv2.resize(m, wh, interpolation=cv2.INTER_NEAREST)
        inner = cv2.distanceTransform((m > 127).astype(np.uint8), cv2.DIST_L2, 5) > erode_px
        uv, z = project(K, v["T_wc"], P)
        d = v["T_wc"][:3, 3] - P
        facing = (N * d).sum(1) / np.linalg.norm(d, axis=1)
        ok = (z > 0.05) & (facing > min_facing) & (uv[:, 0] >= 0) & (uv[:, 0] <= wh[0] - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= wh[1] - 1)
        k = np.flatnonzero(ok)
        ui, vi = np.round(uv[k]).astype(int).T
        k = k[inner[vi, ui]]
        if len(k) == 0:
            continue
        C[i, k] = bilinear(img, uv[k]) / 255
        # squarely, sharply and closely seen frames count most
        Wt[i, k] = facing[k] ** 2 * v["sharp"] * (K[0, 0] / z[k] / 2000.0) ** 2
    L = C.astype(np.float32).mean(-1)
    order = np.argsort(np.where(Wt > 0, L, np.inf), axis=0)
    Ls, Ws = np.take_along_axis(L, order, 0), np.take_along_axis(Wt, order, 0)
    cw = np.cumsum(Ws, 0)
    tot = cw[-1]
    mi = np.argmax(cw >= 0.5 * tot[None], 0)
    med = Ls[mi, np.arange(n)]
    dev = np.abs(L - med[None])
    mad = (Wt * dev).sum(0) / np.maximum(tot, 1e-9)
    inl = (Wt > 0) & (dev <= np.maximum(0.04, 2.0 * mad)[None])
    w = Wt * inl
    rgb = (w[..., None] * C.astype(np.float32)).sum(0) / np.maximum(w.sum(0), 1e-9)[:, None]
    # for the view model: a looser cut, which keeps the paint's sheen and the band's glints but not the mask's misses
    soft = (Wt > 0) & (dev <= np.maximum(0.15, 3.5 * mad)[None])
    return rgb, (Wt > 0).sum(0), inl.sum(0), L, Wt * soft


def sh_basis(d):
    """gsplat's real spherical harmonics of degree 1 and 2 (no constant), for unit directions d [..., 3]."""
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    c1, b = 0.48860251190292, -1.092548430592079 * z
    return np.stack([-c1 * y, c1 * z, -c1 * x, 0.5462742152960395 * 2 * x * y, b * y,
                     0.9461746957575601 * z * z - 0.3153915652525201, b * x, 0.5462742152960395 * (x * x - y * y)], -1)


def rz(a):
    c, s = np.cos(a), np.sin(a)
    R = np.zeros(np.shape(a) + (3, 3))
    R[..., 0, 0], R[..., 0, 1], R[..., 1, 0], R[..., 1, 1], R[..., 2, 2] = c, -s, s, c, 1
    return R


def view_model(pts, N, P, vs, L, Ws, good, Ldc, base, lam=0.02):
    """How each height of the thermos brightens and darkens with the view: one degree-2 spherical harmonic per 4 mm of
    height (lid top and base apart), fitted to every frame's look at that height, each in its sample's own turn about
    the axis (the body is turned and the hangar's light comes from above), then turned back to every sample. So the
    sheen and the band's glints look the same from any side, also the sides no frame saw, and the thermos may be spun."""
    phi = np.arctan2(pts[:, 1], pts[:, 0])
    part = np.where(N[:, 2] > 0.7, 1, np.where(N[:, 2] < -0.7, 2, 0))
    zb = np.round(pts[:, 2] / 0.004).astype(int)
    key = part * 10000 + (zb - zb.min())
    bins, bi = np.unique(key, return_inverse=True)
    nb = len(bins)
    A = np.zeros((nb, 9, 9))
    bvec = np.zeros((nb, 9))
    Rl = rz(-phi)
    for i, v in enumerate(vs):
        k = np.flatnonzero((Ws[i] > 0) & good & base)  # the paint's sheen, not the label's glare
        if len(k) == 0:
            continue
        d = P[k] - v["T_wc"][:3, 3]
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        dl = np.einsum("nij,nj->ni", Rl[k], d)
        Y = np.concatenate([np.ones((len(k), 1)), sh_basis(dl)], 1)
        w = Ws[i, k]
        np.add.at(A, bi[k], w[:, None, None] * Y[:, :, None] * Y[:, None, :])
        np.add.at(bvec, bi[k], w[:, None] * Y * (L[i, k] - Ldc[k])[:, None])  # each sample's own colour apart (the label)
    # each height also counts its neighbours (within 8 mm, the same part): no steps between the bins
    pb, zz = bins // 10000, bins % 10000
    As, bs = A.copy(), bvec.copy()
    for off, wgt in ((-2, 0.25), (-1, 0.6), (1, 0.6), (2, 0.25)):
        j = np.searchsorted(bins, bins + off)
        hit = (j < nb) & (bins[np.minimum(j, nb - 1)] == bins + off)
        As[hit] += wgt * A[j[hit]]
        bs[hit] += wgt * bvec[j[hit]]
    A, bvec = As, bs
    tot = A[:, 0, 0]
    reg = lam * np.maximum(tot, 1e-9)[:, None, None] * np.diag([0] + [1] * 8)[None]
    ok = tot > 0
    sol = np.zeros((nb, 9))
    sol[ok] = np.linalg.solve(A[ok] + reg[ok] + 1e-9 * np.eye(9)[None], bvec[ok][..., None])[..., 0]
    k8 = sol[:, 1:]
    mean_view = np.where(ok, (A[:, 0, 1:] * k8).sum(1) / np.maximum(tot, 1e-9) + sol[:, 0], 0)  # its mean over the frames
    # each sample: its bin's harmonic turned to its own azimuth (fitted on directions, so no rotation formulas)
    D = np.random.default_rng(0).normal(size=(64, 3))
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    Yd = sh_basis(D)
    pinv = np.linalg.pinv(Yd)
    out = np.zeros((len(pts), 8))
    for s in range(0, len(pts), 20000):
        j = np.arange(s, min(s + 20000, len(pts)))
        Dl = np.einsum("nij,mj->nmi", Rl[j], D)
        f = np.einsum("nmk,nk->nm", sh_basis(Dl), k8[bi[j]])
        out[j] = f @ pinv.T
    return out, mean_view[bi], ok[bi]


def neutral(pts, N, rgb, thresh=0.16):
    """The steel band and the grey lid are neutral; what tints them in the video is the basket and the screwdriver
    nearby, which move in the sim. Heights whose median is grey lose their tint."""
    part = np.where(N[:, 2] > 0.7, 1, np.where(N[:, 2] < -0.7, 2, 0))
    zb = np.round(pts[:, 2] / 0.002).astype(int)
    sat = rgb.max(1) - rgb.min(1)
    out = rgb.copy()
    for key in np.unique(part * 100000 + zb):
        sel = (part * 100000 + zb) == key
        if np.median(sat[sel]) < thresh:
            out[sel] = rgb[sel].mean(1, keepdims=True)
    return out


def fill(pts, N, rgb, used, min_views):
    """What no frame saw well takes its height's colour (the paint's, not the label's: from the samples near the height's
    median), blended in over the samples seen by few frames and smoothed over 1.5 cm of surface, so no seam shows
    where the seen side ends."""
    from scipy.spatial import cKDTree

    part = np.where(N[:, 2] > 0.7, 1, np.where(N[:, 2] < -0.7, 2, 0))
    zb = np.round(pts[:, 2] / 0.002).astype(int)
    good = used >= min_views
    base = base_material(pts, N, rgb, good)
    height = np.zeros_like(rgb)
    for p in (0, 1, 2):
        sel = part == p
        src_all = sel & good & base
        if not src_all.any():
            src_all = sel & good
        if not src_all.any():
            src_all = good
        for b in np.unique(zb[sel]):
            src = src_all & (np.abs(zb - b) <= 3)
            if not src.any():
                d = np.abs(zb[src_all] - b)
                src = src_all & (np.abs(zb - b) == d.min())
            height[sel & (zb == b)] = np.median(rgb[src], 0)
    w = np.clip((used - (min_views + 1)) / 8.0, 0, 1)  # few frames: noisy (shadowed sides, the edge of the mask)
    tree = cKDTree(pts)
    _, j = tree.query(pts, k=48, distance_upper_bound=0.015)
    ok = j < len(pts)
    w = (np.where(ok, w[np.minimum(j, len(pts) - 1)], 0).sum(1) / np.maximum(ok.sum(1), 1))
    seen = np.where(good[:, None], rgb, height)
    return w[:, None] * seen + (1 - w[:, None]) * height


def base_material(pts, N, rgb, good, tol=0.12):
    """The samples in the colour of their height's paint (or steel, or lid): not the label, the logo or the lid's clip."""
    part = np.where(N[:, 2] > 0.7, 1, np.where(N[:, 2] < -0.7, 2, 0))
    zb = np.round(pts[:, 2] / 0.004).astype(int)
    base = np.zeros(len(pts), bool)
    for key in np.unique(part * 100000 + zb):
        sel = (part * 100000 + zb) == key
        src = sel & good
        if src.sum() < 10:
            base |= sel
            continue
        med = np.median(rgb[src], 0)
        base |= sel & (np.abs(rgb - med).max(1) < tol)
    return base


def splat_into(img, K, T_wc, P, N, col):
    uv, z = project(K, T_wc, P)
    d = T_wc[:3, 3] - P
    front = ((N * d).sum(1) > 0) & (z > 0.05)
    k = np.flatnonzero(front)
    k = k[np.argsort(-z[k])]  # far first, near last: the near one stays
    u, v = np.round(uv[k]).astype(int).T
    h, w = img.shape[:2]
    out = img.copy()
    for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
        uu, vv = u + du, v + dv
        s = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
        out[vv[s], uu[s]] = (col[k[s]] * 255).astype(np.uint8)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--object", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--check")
    p.add_argument("--turntable")
    p.add_argument("--samples", type=int, default=140000)
    p.add_argument("--erode-px", type=int, default=5)
    p.add_argument("--min-facing", type=float, default=0.35)
    p.add_argument("--min-views", type=int, default=3)
    a = p.parse_args()
    data, obj = Path(a.data).expanduser(), Path(a.object).expanduser()
    pts, N, old, at = sample(obj, a.samples)
    P = pts + at
    K, wh, vs = views(data, obj, "train")
    rgb, seen, used, L, Ws = bake(P, N, K, wh, vs, data, a.erode_px, a.min_facing)
    good = used >= a.min_views
    Ldc = rgb.mean(1)
    base = base_material(pts, N, rgb, good)
    rgb = neutral(pts, N, fill(pts, N, rgb, used, a.min_views))
    sh, mean_view, fitted = view_model(pts, N, P, vs, L, Ws, good, Ldc, base)
    flat = rgb.copy()
    rgb = np.clip(rgb - mean_view[:, None], 0, 1)  # the view term's mean over the frames is in the base colour already
    print(f"views {len(vs)}  samples {len(P)}  seen by >= {a.min_views}: {good.mean():.1%}  median views {int(np.median(seen))}"
          f"  view model on {fitted.mean():.1%}, |sh| p50/p95 {np.percentile(np.abs(sh).max(1), [50, 95]).round(3)}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, pts=pts.astype(np.float32), normals=N.astype(np.float32), rgb=rgb.astype(np.float32),
                        sh=sh.astype(np.float32),
                        views=used.astype(np.int16), mesh="objects/thermos/fit/mesh.glb", prop_position_m=at)
    print("wrote", a.out)
    if a.turntable:
        # the thermos from all round at the robot's distance and height, on grey: seams show here, not in the video's views
        tiles = []
        Kt = np.array([[900.0, 0, 160], [0, 900.0, 240], [0, 0, 1]])
        c0 = P.mean(0)
        for az in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            eye = c0 + 0.55 * np.array([np.cos(az) * np.cos(0.7), np.sin(az) * np.cos(0.7), np.sin(0.7)])
            z = c0 - eye
            z /= np.linalg.norm(z)
            x = np.cross(z, [0, 0, 1.0])
            x /= np.linalg.norm(x)
            T = np.eye(4)
            T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
            T[:3, 3] = eye
            d = P - eye
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            lit = np.clip(rgb + (sh_basis(d) * sh).sum(1)[:, None], 0, 1)
            im = splat_into(np.full((480, 320, 3), 128, np.uint8), Kt, T, P, N, lit)
            cv2.putText(im, f"{np.degrees(az):.0f} deg", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
            tiles.append(im)
        cv2.imwrite(a.turntable, cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR))
        print("wrote", a.turntable)
    if a.check:
        _, _, test = views(data, obj, "test")
        fr = json.load(open(obj / "masks.json"))["frames"]
        area = {x["file"]: x.get("area_px", 0) for x in fr}
        test = sorted(test, key=lambda v: -area.get(v["file"], 0))
        rows = []
        for v in test[:: max(1, len(test) // 4)][:4]:
            img = cv2.cvtColor(cv2.imread(str(data / v["file"])), cv2.COLOR_BGR2RGB)
            uv, _ = project(K, v["T_wc"], P)
            x0, y0 = np.maximum(uv.min(0) - 40, 0).astype(int)
            x1, y1 = np.minimum(uv.max(0) + 40, [wh[0] - 1, wh[1] - 1]).astype(int)
            d = P - v["T_wc"][:3, 3]
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            lit = np.clip(rgb + (sh_basis(d) * sh).sum(1)[:, None], 0, 1)
            tiles = [img[y0:y1, x0:x1], splat_into(img, K, v["T_wc"], P, N, lit)[y0:y1, x0:x1],
                     splat_into(img, K, v["T_wc"], P, N, flat)[y0:y1, x0:x1], splat_into(img, K, v["T_wc"], P, N, old)[y0:y1, x0:x1]]
            tiles = [cv2.resize(t, (int(360 * t.shape[1] / t.shape[0]), 360), interpolation=cv2.INTER_AREA) for t in tiles]
            for t, s in zip(tiles, ("video " + v["file"][-10:-4], "baked + view", "baked flat", "old texture")):
                cv2.putText(t, s, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
            rows.append(np.hstack(tiles))
        wmax = max(r.shape[1] for r in rows)
        rows = [np.pad(r, ((0, 0), (0, wmax - r.shape[1]), (0, 0))) for r in rows]
        cv2.imwrite(a.check, cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
        print("wrote", a.check)


if __name__ == "__main__":
    main()
