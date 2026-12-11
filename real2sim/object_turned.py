"""A cup's textured mesh without a mesh generator: object_fit.py's turned profile, hollowed to a wall thickness (or
closed, a bottle: no inside, a lid across the top), its colours averaged from the frames. For round objects without a handle; SAM 3D Objects covers the rest.

The surface is one closed profile turned about the axis: base centre, base edge, up the outside, over the rim, down the
inside, floor centre. The texture follows it (u the angle, v the distance along the profile). A texel takes the colours
of the sharpest frames that see it: the surface faces the camera there, the pixel lies in the object's mask and, for
the inside, the line to the camera leaves through the rim. Texels no frame sees (the underside) take the nearest colour
along the profile. The inside's shape is not measured: --wall-mm and --floor-mm are assumptions.
"""

from __future__ import annotations

import math

import numpy as np


def profile(radii: np.ndarray, height: float, wall: float, floor: float, n: int = 48,
            closed: bool = False) -> tuple[np.ndarray, dict]:
    """The closed profile [k, 2] of (radius, height above the base), and where its inside starts."""
    from scipy.interpolate import PchipInterpolator

    u = np.linspace(0, height, len(radii))
    r = PchipInterpolator(u, radii)
    z = np.linspace(0, height, n)
    outside = np.column_stack([r(z), z])
    if closed:
        return np.concatenate([[[0.0, 0.0]], outside, [[0.0, height]]]), {"inside_from": n + 1, "rim_radius": 0.0}
    zi = np.linspace(height, floor, n)
    inside = np.column_stack([np.maximum(r(zi) - wall, 0.2 * radii.min()), zi])
    path = np.concatenate([[[0.0, 0.0]], outside, inside, [[0.0, floor]]])
    return path, {"inside_from": 1 + n, "rim_radius": float(inside[0, 0])}


def turn(path: np.ndarray, sections: int = 96):
    """Vertices, faces and texture coordinates of the profile turned about z (the seam's vertices doubled)."""
    k, m = len(path), sections + 1
    a = np.linspace(0, 2 * math.pi, m)
    V = np.stack([path[:, None, 0] * np.cos(a), path[:, None, 0] * np.sin(a), np.repeat(path[:, None, 1], m, 1)], -1)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    uv = np.stack([np.broadcast_to(a / (2 * math.pi), (k, m)), np.repeat((s / s[-1])[:, None], m, 1)], -1)
    i, j = np.meshgrid(np.arange(k - 1), np.arange(m - 1), indexing="ij")
    p = (i * m + j).ravel()
    F = np.concatenate([np.column_stack([p, p + 1, p + m + 1])[(i > 0).ravel()],
                        np.column_stack([p, p + m + 1, p + m])[(i < k - 2).ravel()]])
    return V.reshape(-1, 3), F, uv.reshape(-1, 2)


def white_balance(tex: np.ndarray, white: float, share: float = 0.02) -> tuple[np.ndarray, list[float]]:
    """The sRGB texture with the room's light divided out: one gain per channel, in linear light, that takes the mean of
    its brightest ``share`` of texels to the reflectance ``white``. Right only if something on the object is white."""
    c = tex.astype(np.float64) / 255.0
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    luminance = linear @ [0.2126, 0.7152, 0.0722]
    gains = white / np.maximum(linear[luminance >= np.quantile(luminance, 1 - share)].mean(axis=0), 1e-6)
    linear = np.clip(linear * gains, 0.0, 1.0)
    out = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
    return np.round(out * 255).astype(np.uint8), gains.round(3).tolist()


def bake(data, views: list, sharpness: dict, K: np.ndarray, size, path: np.ndarray, info: dict, origin: np.ndarray,
         height: float, px: tuple[int, int] = (1024, 1024), best: int = 6) -> tuple[np.ndarray, float]:
    """The texture [rows, columns, 3] (RGB, row 0 at v = 1) and the share of texels a frame saw. origin is the base's
    centre in the world."""
    import cv2
    from scipy.ndimage import distance_transform_edt

    cols, rows = px
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    v = (np.arange(rows) + 0.5) / rows * s[-1]
    r, z = np.interp(v, s, path[:, 0]), np.interp(v, s, path[:, 1])
    seg = np.clip(np.searchsorted(s, v, side="right") - 1, 0, len(path) - 2)
    d = path[seg + 1] - path[seg]
    d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    inner = np.repeat((seg >= info["inside_from"])[:, None], cols, 1).ravel()
    a = (np.arange(cols) + 0.5) / cols * 2 * math.pi
    ca, sa = np.cos(a), np.sin(a)
    P = np.stack([r[:, None] * ca, r[:, None] * sa, np.repeat(z[:, None], cols, 1)], -1).reshape(-1, 3)
    # The outward normal is the profile's direction turned a quarter: (dz, -dr).
    N = np.stack([d[:, 1:2] * ca, d[:, 1:2] * sa, np.repeat(-d[:, :1], cols, 1)], -1).reshape(-1, 3)

    top_w = np.zeros((best, len(P)), np.float32)
    top_c = np.zeros((best, len(P), 3), np.float32)
    for view in views:
        C = view.center - origin
        ray = C - P
        dist = np.linalg.norm(ray, axis=1)
        facing = np.einsum("ij,ij->i", N, ray) / dist
        ok = facing > 0.2
        t = (height - P[:, 2]) / np.where(np.abs(ray[:, 2]) < 1e-9, 1e-9, ray[:, 2])
        out = P[:, :2] + t[:, None] * ray[:, :2]
        ok &= ~inner | (np.linalg.norm(out, axis=1) < 0.97 * info["rim_radius"])
        idx = np.flatnonzero(ok)
        X = (P[idx] + origin) @ view.T_cw[:3, :3].T + view.T_cw[:3, 3]
        uv = X[:, :2] / X[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
        scale = view.wh[0] / size[0]
        mu = np.round((uv + 0.5) * scale - 0.5).astype(int)
        inside = (mu >= 2).all(axis=1) & (mu[:, 0] < view.wh[0] - 2) & (mu[:, 1] < view.wh[1] - 2)
        idx, uv, mu = idx[inside], uv[inside], mu[inside]
        # Two working pixels inside the mask, so that the table and the rim's far side do not bleed in.
        solid = cv2.erode(view.mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        keep = solid[mu[:, 1], mu[:, 0]]
        idx, uv = idx[keep], uv[keep]
        if len(idx) == 0:
            continue
        img = cv2.cvtColor(cv2.imread(str(data / view.file)), cv2.COLOR_BGR2RGB).astype(np.float32)
        colour = np.concatenate([cv2.remap(img, q[:, 0:1].astype(np.float32), q[:, 1:2].astype(np.float32),
                                           cv2.INTER_LINEAR) for q in np.array_split(uv, len(uv) // 30000 + 1)])
        w = (facing[idx] ** 2 * sharpness[view.file] / dist[idx]).astype(np.float32)
        colour = colour.reshape(-1, 3)
        for b in range(best):  # insert into each texel's sorted list of its best frames
            better = w > top_w[b, idx]
            old_w, old_c = top_w[b, idx].copy(), top_c[b, idx].copy()
            top_w[b, idx] = np.where(better, w, old_w)
            top_c[b, idx] = np.where(better[:, None], colour, old_c)
            w, colour = np.where(better, old_w, w), np.where(better[:, None], old_c, colour)
    total = top_w.sum(axis=0)
    tex = (top_w[..., None] * top_c).sum(axis=0) / np.maximum(total, 1e-9)[:, None]
    tex, seen = tex.reshape(rows, cols, 3), total.reshape(rows, cols) > 0
    if not seen.any():
        raise ValueError("no frame sees the surface")
    near = distance_transform_edt(~seen, return_distances=False, return_indices=True)
    tex = tex[near[0], near[1]]
    return np.clip(tex[::-1], 0, 255).astype(np.uint8), float(seen.mean())
