"""Real2Sim B2: one graspable object as a mesh at metric scale and placement, from SAM 3D Objects' mesh and the
object's mask in every view; and the same object as a simple shape (box or cylinder) fitted the same way, to compare.

SAM 3D Objects makes a full, textured mesh from one image, but its size and pose come from a monocular guess. Here the
mesh only lends its shape: its scale, rotation and position are fitted to what the dataset measured in metres.

  1. Visual hull. Every training frame's mask carves a voxel grid over the seed box (the board for a phone capture):
     a voxel stays when it projects into the mask in at least --keep-frac of the frames that see it. The hull holds
     the object (it is never smaller, up to mask errors) and is metric, because the camera poses are.
  2. Simple shape. A box or a cylinder (objects.py's fits) to the hull, standing on the support, then refined against
     the masks like the mesh.
  3. Mesh. For each SAM 3D mesh: 24 orientations (its principal axes onto the hull's), each scaled and moved onto the
     hull by a similarity ICP; the best few, and the mesh standing up, are refined (scale, rotation, translation)
     against every training view's mask (the mesh's surface must project inside the mask, and the mask's outline must
     be covered), the support (its lowest points on the surface) and, when the dataset has LiDAR, the returns inside
     the hull; then once more with the mesh's proportions free, as one image does not show them. The mesh with the
     lowest training cost is kept; the report has its score with and without the new proportions.
  4. Checks, on frames the fit never used (split "test"): mask IoU and the mean outline distance (px) of both fits;
     the fitted dimensions against --measured (a ruler); with --physics, rest and tilt tests (object_physics.py).
  5. Export to DATA/objects/NAME/fit/: mesh.glb (the textured mesh in metres, its origin at its centre of mass, axes
     the world's), collision.npz (convex pieces, world/hulls.py arrays, CoACD), object.json; the simple shape goes
     into DATA/objects/objects.json (world/objects.py) and the object's removal box into removal.json, as objects.py
     writes them; report.json and heldout.jpg (both fits' outlines on held-out frames).

Inputs: DATA from ingest.py or phone_ingest.py; DATA/objects/NAME/masks/<image stem>.png (object_gen/segment.py) and
DATA/objects/NAME/sam3d/*.glb (object_gen/generate.py).

    uv run --no-project --python 3.12 --with numpy --with scipy --with opencv-python-headless --with trimesh \\
        --with fast-simplification --with pillow --with mujoco --with coacd \\
        python real2sim/object_fit.py DATA mug [--measured 95,82,82] [--mass 0.31] [--physics]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import objects as lidar_objects

SIGNED_PERMUTATIONS = [P for P in (np.array(np.eye(3)[list(p)]) * np.array(s)[:, None]
                                   for p in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
                                   for s in ((1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1), (-1, 1, 1), (-1, 1, -1),
                                             (-1, -1, 1), (-1, -1, -1)))
                       if np.linalg.det(P) > 0]
COVER_CLIP_PX = 60.0


# ----------------------------------------------------------------------------------------------------------- data

def load_frames(data: Path):
    fj = json.loads((data / "frames.json").read_text())
    cam = fj["camera"]
    K = np.array([[cam["fx"], 0.0, cam["cx"]], [0.0, cam["fy"], cam["cy"]], [0.0, 0.0, 1.0]])
    return K, (int(cam["width"]), int(cam["height"])), fj["frames"], fj.get("world", "")


def scaled_camera(K: np.ndarray, size: tuple[int, int], side: int):
    """The camera at a working resolution of at most ``side`` pixels on the long side."""
    s = min(1.0, side / max(size))
    Ks = K.copy()
    Ks[0, 0] *= s
    Ks[1, 1] *= s
    Ks[0, 2] = (K[0, 2] + 0.5) * s - 0.5
    Ks[1, 2] = (K[1, 2] + 0.5) * s - 0.5
    return Ks, (round(size[0] * s), round(size[1] * s))


def mask_path(data: Path, name: str, frame: dict) -> Path:
    return data / "objects" / name / "masks" / (Path(frame["file"]).stem + ".png")


def load_mask(path: Path, wh: tuple[int, int], min_px: int = 50) -> np.ndarray | None:
    import cv2

    if not path.exists():
        return None
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    if (m.shape[1], m.shape[0]) != wh:
        m = cv2.resize(m, wh, interpolation=cv2.INTER_AREA)
    m = m > 127
    return m if m.sum() >= min_px else None


class View:
    """One frame at the working resolution: its pose, the object's mask, the distance (px) from every pixel outside the
    mask to the mask, and samples of the mask's outline away from the image border."""

    def __init__(self, frame: dict, mask: np.ndarray, K: np.ndarray, wh: tuple[int, int], max_contour: int = 300):
        import cv2

        self.file, self.split = frame["file"], frame["split"]
        T_wc = np.array(frame["T_world_camera"], float)
        self.T_cw = np.linalg.inv(T_wc)
        self.center = T_wc[:3, 3]
        self.K, self.wh, self.mask = K, wh, mask
        self.dt_out = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = np.concatenate([q.reshape(-1, 2) for q in contours]).astype(np.float64)
        w, h = wh
        inner = (c[:, 0] > 2) & (c[:, 0] < w - 3) & (c[:, 1] > 2) & (c[:, 1] < h - 3)
        self.touches_border = bool((~inner).any())
        c = c[inner]
        if len(c) > max_contour:
            c = c[np.linspace(0, len(c) - 1, max_contour).astype(int)]
        self.contour = c

    def project(self, P: np.ndarray):
        cam = P @ self.T_cw[:3, :3].T + self.T_cw[:3, 3]
        z = cam[:, 2]
        uv = cam[:, :2] / np.maximum(z, 1e-6)[:, None] * [self.K[0, 0], self.K[1, 1]] + [self.K[0, 2], self.K[1, 2]]
        return uv, z

    def inside_image(self, uv, z):
        w, h = self.wh
        return (z > 0.01) & (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h - 1)

    def outside_px(self, uv, z) -> np.ndarray:
        """How far (px) each projected point lies outside the mask (0 inside, and for points outside the image)."""
        from scipy.ndimage import map_coordinates

        ok = self.inside_image(uv, z)
        d = np.zeros(len(uv))
        d[ok] = map_coordinates(self.dt_out, [uv[ok, 1], uv[ok, 0]], order=1, mode="nearest")
        return d

    def cover_px(self, outline_uv: np.ndarray) -> np.ndarray:
        """How far (px) each sample of the mask's outline lies from the shape's projected outline."""
        from scipy.spatial import cKDTree

        if len(self.contour) == 0:
            return np.zeros(0)
        if len(outline_uv) == 0:
            return np.full(len(self.contour), COVER_CLIP_PX)
        d, _ = cKDTree(outline_uv).query(self.contour, k=1, distance_upper_bound=COVER_CLIP_PX)
        return np.minimum(d, COVER_CLIP_PX)

    def outline(self, V: np.ndarray, topo: "Topology", step_px: float = 1.5) -> np.ndarray:
        """The shape's outline as this camera sees it, sampled every ``step_px``: the edges between a face turned
        towards the camera and one turned away (and open edges), projected."""
        tri = V[topo.F]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        facing = np.einsum("ij,ij->i", n, tri.mean(axis=1) - self.center) < 0
        E = np.concatenate([topo.adj_edges[facing[topo.adj_faces[:, 0]] != facing[topo.adj_faces[:, 1]]],
                            topo.open_edges])
        uv, z = self.project(V)
        ok = (z[E[:, 0]] > 0.01) & (z[E[:, 1]] > 0.01)
        a, b = uv[E[ok, 0]], uv[E[ok, 1]]
        if len(a) == 0:
            return np.zeros((0, 2))
        k = np.clip(np.ceil(np.linalg.norm(b - a, axis=1) / step_px).astype(int), 1, 400)
        edge = np.repeat(np.arange(len(a)), k + 1)
        start = np.repeat(np.cumsum(k + 1) - (k + 1), k + 1)
        t = (np.arange(len(edge)) - start) / np.repeat(k, k + 1)
        return a[edge] + t[:, None] * (b - a)[edge]

    def rasterize(self, V: np.ndarray, F: np.ndarray) -> np.ndarray:
        import cv2

        uv, z = self.project(V)
        out = np.zeros((self.wh[1], self.wh[0]), np.uint8)
        ok = (z[F] > 0.01).all(axis=1)
        for tri in np.round(uv[F[ok]] * 8).astype(np.int32):
            cv2.fillConvexPoly(out, tri, 1, lineType=cv2.LINE_8, shift=3)
        return out.astype(bool)


def load_views(data: Path, name: str, frames: list, K: np.ndarray, size, side: int,
               min_score: float = 0.0) -> list[View]:
    """The frames with a mask that the segmenter scored at least min_score (masks.json)."""
    Ks, wh = scaled_camera(K, size, side)
    scores = {}
    if min_score > 0:
        listed = json.loads((data / "objects" / name / "masks.json").read_text())["frames"]
        scores = {e["file"]: e.get("score", 0.0) for e in listed}
    views = []
    for f in frames:
        m = load_mask(mask_path(data, name, f), wh)
        if m is not None and scores.get(f["file"], 1.0) >= min_score:
            views.append(View(f, m, Ks, wh))
    return views


def spread(items: list, k: int) -> list:
    if len(items) <= k:
        return list(items)
    return [items[i] for i in np.linspace(0, len(items) - 1, k).round().astype(int)]


# ----------------------------------------------------------------------------------------------------- visual hull

def visual_hull(views: list[View], lo, hi, voxel: float, keep_frac: float, min_views: int, dilate_px: int = 2):
    """The voxel centres [N, 3] that project into the masks of at least ``keep_frac`` of the views that see them,
    over the box lo..hi."""
    import cv2

    axes = [np.arange(a + voxel / 2, b, voxel) for a, b in zip(lo, hi)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    seen = np.zeros(len(grid), np.int32)
    inside = np.zeros(len(grid), np.int32)
    kernel = np.ones((2 * dilate_px + 1, 2 * dilate_px + 1), np.uint8)
    for v in views:
        m = cv2.dilate(v.mask.astype(np.uint8), kernel) > 0
        uv, z = v.project(grid)
        ok = v.inside_image(uv, z)
        ui, vi = np.round(uv[ok, 0]).astype(int), np.round(uv[ok, 1]).astype(int)
        seen[ok] += 1
        inside[np.flatnonzero(ok)[m[vi, ui]]] += 1
    keep = (seen >= min_views) & (inside >= keep_frac * seen)
    return grid[keep]


def hull_surface(points: np.ndarray, voxel: float) -> np.ndarray:
    """The hull's voxels with an empty face neighbour (its surface)."""
    ijk = np.round((points - points.min(axis=0)) / voxel).astype(np.int64)
    occupied = {tuple(c) for c in ijk}
    steps = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    surf = [any((c[0] + a, c[1] + b, c[2] + d) not in occupied for a, b, d in steps) for c in map(tuple, ijk)]
    return points[np.array(surf, bool)]


def carve(views: list[View], box: dict, support_z: float, voxel: float, keep_frac: float, min_views: int) -> dict:
    """A coarse hull over the seed box, then a fine one over the coarse hull's largest piece."""
    c, h = np.asarray(box["center"], float), np.asarray(box["half"], float)
    lo = np.array([c[0] - h[0], c[1] - h[1], max(support_z, c[2] - h[2])])
    hi = c + h
    coarse_voxel = max(voxel * 4, 0.01)
    coarse = visual_hull(views, lo, hi, coarse_voxel, keep_frac, min_views)
    if len(coarse) == 0:
        raise SystemExit("the masks carve the seed box empty: check the masks and the poses (or --keep-frac)")
    coarse = coarse[lidar_objects.largest_cluster(coarse, coarse_voxel * 1.01)]
    lo2 = np.maximum(coarse.min(axis=0) - 2 * coarse_voxel, lo)
    hi2 = np.minimum(coarse.max(axis=0) + 2 * coarse_voxel, hi)
    lo2[2] = support_z
    fine = visual_hull(views, lo2, hi2, voxel, keep_frac, min_views)
    fine = fine[lidar_objects.largest_cluster(fine, voxel * 1.01)]
    surf = hull_surface(fine, voxel)
    touches = bool((fine.min(axis=0)[:2] <= lo[:2] + voxel).any() or (fine.max(axis=0) >= hi - voxel).any())
    return {"points": fine, "surface": surf, "voxel": voxel, "touches_seed_box": touches,
            "extent_m": (fine.max(axis=0) - fine.min(axis=0) + voxel).round(4).tolist(),
            "volume_m3": float(len(fine) * voxel ** 3)}


# ------------------------------------------------------------------------------------------------------- shapes

def robust(d: np.ndarray, delta: float) -> np.ndarray:
    """Residuals whose squares are twice the Huber loss of d (quadratic up to delta, linear after)."""
    d = np.abs(d)
    return np.where(d <= delta, d, np.sqrt(np.maximum(2 * delta * d - delta * delta, 0.0)))


class Topology:
    """Faces, the edges between neighbouring faces and the open edges, for outlines."""

    def __init__(self, tm):
        import trimesh

        self.F = np.asarray(tm.faces, np.int64)
        self.adj_faces = np.asarray(tm.face_adjacency, np.int64).reshape(-1, 2)
        self.adj_edges = np.asarray(tm.face_adjacency_edges, np.int64).reshape(-1, 2)
        once = trimesh.grouping.group_rows(tm.edges_sorted, require_count=1)
        self.open_edges = np.asarray(tm.edges_sorted[once], np.int64).reshape(-1, 2)


class Mesh:
    """A mesh for fitting: surface samples and a lighter copy for outlines and rasterizing, in its own frame."""

    def __init__(self, V: np.ndarray, F: np.ndarray, n_samples: int = 4000, raster_faces: int = 3000, seed: int = 0):
        import trimesh

        tm = trimesh.Trimesh(V, F, process=True)
        tm.merge_vertices()
        self.tm = tm
        self.samples = np.asarray(trimesh.sample.sample_surface(tm, n_samples, seed=seed)[0], float)
        light = tm
        if len(tm.faces) > raster_faces:
            try:
                light = tm.simplify_quadric_decimation(face_count=raster_faces)
            except Exception:  # noqa: BLE001 - no decimator: rasterize the full mesh
                light = tm
        self.V, self.F = np.asarray(light.vertices, float), np.asarray(light.faces, np.int64)
        self.topo = Topology(light)
        self.pivot = self.samples.mean(axis=0)


def rotvec_matrix(r) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(r).as_matrix()


class MeshFit:
    """The mesh placed by x = [log scale, rotation vector, centre, and optionally the log stretch along each of the
    mesh's own axes]: world = s R D (p - pivot) + t. A mesh made from one image has the right shape but guessed
    proportions (the depth, above all), which the stretch puts right from the other views."""

    STRETCH_PX = 5.0  # what the prior charges for a stretch by a factor e, in pixels of outline: 0.5 px for 10 %

    def __init__(self, mesh: Mesh):
        self.mesh = mesh

    def matrix(self, x) -> np.ndarray:
        M = np.eye(4)
        M[:3, :3] = math.exp(x[0]) * rotvec_matrix(x[1:4]) @ np.diag(self.stretch(x))
        M[:3, 3] = np.asarray(x[4:7], float) - M[:3, :3] @ self.mesh.pivot
        return M

    def stretch(self, x) -> np.ndarray:
        return np.exp(np.asarray(x[7:10], float)) if len(x) > 7 else np.ones(3)

    def prior(self, x) -> np.ndarray:
        """Small stretches, none of them in common (that is the scale's)."""
        k = np.asarray(x[7:10], float)
        return np.concatenate([self.STRETCH_PX * k, [100.0 * k.sum()]]) if len(k) else np.zeros(1)

    def apply(self, x, P):
        M = self.matrix(x)
        return P @ M[:3, :3].T + M[:3, 3]

    def samples(self, x):
        return self.apply(x, self.mesh.samples)

    def vertices(self, x):
        return self.apply(x, self.mesh.V)

    @property
    def topo(self):
        return self.mesh.topo


class PrimitiveFit:
    """A box (x = [log sx, log sy, log sz, cx, cy, yaw], full extents) or an upright cylinder (x = [log r, log h, cx,
    cy]) standing on the support."""

    def __init__(self, shape: str, support_z: float, n_samples: int = 4000, seed: int = 0):
        import trimesh

        self.shape, self.support_z = shape, support_z
        unit = trimesh.creation.box((1.0, 1.0, 1.0)) if shape == "box" else trimesh.creation.cylinder(
            radius=1.0, height=1.0, sections=48)
        self.unit = unit
        self.unit_samples = np.asarray(trimesh.sample.sample_surface(unit, n_samples, seed=seed)[0], float)
        self.topo = Topology(unit)

    def params(self, x):
        if self.shape == "box":
            size = np.exp(x[0:3])
            return size, np.array([x[3], x[4], self.support_z + size[2] / 2]), float(x[5])
        r, h = math.exp(x[0]), math.exp(x[1])
        return np.array([r, r, h]), np.array([x[2], x[3], self.support_z + h / 2]), 0.0

    def matrix(self, x) -> np.ndarray:
        size, c, yaw = self.params(x)
        M = np.eye(4)
        Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
        M[:3, :3] = Rz @ np.diag(size)
        M[:3, 3] = c
        return M

    def apply(self, x, P):
        M = self.matrix(x)
        return P @ M[:3, :3].T + M[:3, 3]

    def samples(self, x):
        return self.apply(x, self.unit_samples)

    def vertices(self, x):
        return self.apply(x, np.asarray(self.unit.vertices, float))

    @property
    def F(self):
        return np.asarray(self.unit.faces, np.int64)


class TurnedFit:
    """A solid of revolution standing on the support: x = [log height, cx, cy, base offset, log radius at LEVELS
    heights, evenly spaced from the base to the rim]. For cups, bottles, cans and bowls (no handle)."""

    LEVELS = 9
    SECTIONS = 64

    def __init__(self, support_z: float, free_base: bool = False, smooth: float = 6.0, n_samples: int = 4000):
        import trimesh

        self.support_z, self.free_base, self.smooth = support_z, free_base, smooth
        k, m = self.LEVELS, self.SECTIONS
        a = np.arange(m) * 2 * math.pi / m
        # Unit vertices as (level, radius factor, angle): the rings, then the two caps' centres.
        self.level = np.concatenate([np.repeat(np.arange(k, dtype=float), m), [0.0, k - 1.0]])
        self.factor = np.concatenate([np.ones(k * m), [0.0, 0.0]])
        self.angle = np.concatenate([np.tile(a, k), [0.0, 0.0]])
        F = []
        for i in range(k - 1):
            for j in range(m):
                p, q = i * m + j, i * m + (j + 1) % m
                F += [(p, q, q + m), (p, q + m, p + m)]
        for j in range(m):
            F += [(k * m, (j + 1) % m, j), (k * m + 1, (k - 1) * m + j, (k - 1) * m + (j + 1) % m)]
        self.F = np.array(F, np.int64)
        start = np.concatenate([np.zeros(4), np.zeros(k)])
        self.topo = Topology(trimesh.Trimesh(self._place(start, self.level, self.factor, self.angle), self.F,
                                             process=False))
        rng = np.random.default_rng(0)
        n_cap = n_samples // 10
        self.s_level = np.concatenate([rng.uniform(0, k - 1, n_samples - 2 * n_cap), np.zeros(n_cap),
                                       np.full(n_cap, k - 1.0)])
        self.s_factor = np.concatenate([np.ones(n_samples - 2 * n_cap), np.sqrt(rng.uniform(0, 1, 2 * n_cap))])
        self.s_angle = rng.uniform(0, 2 * math.pi, n_samples)

    def height(self, x) -> float:
        return math.exp(x[0])

    def radii(self, x) -> np.ndarray:
        return np.exp(np.asarray(x[4:4 + self.LEVELS], float))

    def _place(self, x, level, factor, angle):
        r = np.interp(level, np.arange(self.LEVELS), self.radii(x)) * factor
        base = self.support_z + (x[3] if self.free_base else 0.0)
        return np.stack([x[1] + r * np.cos(angle), x[2] + r * np.sin(angle),
                         base + level / (self.LEVELS - 1) * self.height(x)], axis=1)

    def samples(self, x):
        return self._place(x, self.s_level, self.s_factor, self.s_angle)

    def vertices(self, x):
        return self._place(x, self.level, self.factor, self.angle)

    def prior(self, x) -> np.ndarray:
        """Keeps neighbouring radii on a smooth profile (second differences of the log radii), and an unused base
        offset at 0."""
        return np.concatenate([self.smooth * np.diff(x[4:4 + self.LEVELS], 2), [0.0 if self.free_base else x[3]]])


def fit_turned(surf: np.ndarray, support_z: float, views, free_base: bool = False):
    """A solid of revolution from the hull's circle, refined against the masks."""
    top = surf[:, 2].max()
    side = surf[(surf[:, 2] > support_z + 0.1 * (top - support_z)) & (surf[:, 2] < support_z + 0.9 * (top - support_z))]
    cc, radius, _ = lidar_objects.fit_circle(side[:, :2])
    model = TurnedFit(support_z, free_base)
    x0 = np.concatenate([[math.log(0.9 * (top - support_z)), cc[0], cc[1], 0.0],
                         np.full(TurnedFit.LEVELS, math.log(radius))])
    x, cost, nfev = refine(model, x0, views, None, None)
    return model, x, cost, nfev


def residuals(model, x, views: list[View], support_z: float | None, Q: np.ndarray | None,
              delta_px: float = 3.0, delta_mm: float = 3.0) -> np.ndarray:
    """Every view's two silhouette terms (each a mean over its points), the support and the observed points."""
    from scipy.spatial import cKDTree

    P = model.samples(x)
    V = model.vertices(x)
    out = []
    for v in views:
        uv, z = v.project(P)
        o = robust(v.outside_px(uv, z), delta_px)
        out.append(o / math.sqrt(len(o)))
        c = v.cover_px(v.outline(V, model.topo))
        if len(c):
            out.append(robust(c, delta_px) / math.sqrt(len(c)))
    if support_z is not None:
        k = max(5, len(P) // 200)
        low = np.partition(P[:, 2], k)[:k].mean()
        out.append(np.array([(low - support_z) * 1000.0 * math.sqrt(len(views))]))
    if Q is not None and len(Q):
        d, _ = cKDTree(P).query(Q)
        out.append(robust(d * 1000.0, delta_mm) * math.sqrt(0.5 * len(views) / len(Q)))
    if hasattr(model, "prior"):
        out.append(model.prior(x) * math.sqrt(len(views)))
    return np.concatenate(out)


def refine(model, x0, views, support_z, Q, max_nfev: int = 120):
    from scipy.optimize import least_squares

    r = least_squares(lambda x: residuals(model, x, views, support_z, Q), np.asarray(x0, float), method="trf",
                      diff_step=2e-3, max_nfev=max_nfev, x_scale="jac")
    return r.x, float(np.sum(r.fun ** 2)), int(r.nfev)


# ------------------------------------------------------------------------------------------------ initialisation

def pca_frame(P: np.ndarray):
    c = P.mean(axis=0)
    _, S, Vt = np.linalg.svd(P - c, full_matrices=False)
    A = Vt.T.copy()
    if np.linalg.det(A) < 0:
        A[:, 2] *= -1
    return c, A, float(np.sqrt(np.mean(np.sum((P - c) ** 2, axis=1))))


def chamfer(A: np.ndarray, B: np.ndarray) -> float:
    from scipy.spatial import cKDTree

    return float(cKDTree(B).query(A)[0].mean() + cKDTree(A).query(B)[0].mean()) / 2


def umeyama(src: np.ndarray, dst: np.ndarray):
    """s, R, t minimising |s R src + t - dst|^2."""
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    xs, xd = src - ms, dst - md
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / np.mean(np.sum(xs ** 2, axis=1)))
    return s, R, md - s * R @ ms


def similarity_icp(src: np.ndarray, dst: np.ndarray, s: float, R: np.ndarray, t: np.ndarray, iters: int = 20,
                   trim: float = 0.9):
    """Trimmed ICP with scale, both directions' closest points (the hull is a closed surface around the object)."""
    from scipy.spatial import cKDTree

    tree_d = cKDTree(dst)
    for _ in range(iters):
        cur = s * src @ R.T + t
        d1, j = tree_d.query(cur)
        d2, i = cKDTree(cur).query(dst)
        a = np.concatenate([src, src[i]])
        b = np.concatenate([dst[j], dst])
        d = np.concatenate([d1, d2])
        keep = d <= np.quantile(d, trim)
        s, R, t = umeyama(a[keep], b[keep])
    return s, R, t


def initial_poses(mesh: Mesh, hull_surface_pts: np.ndarray, keep: int = 3) -> list:
    """The mesh's 24 principal-axis orientations onto the hull, each ICP-refined, the best ``keep`` as (x, chamfer);
    and the mesh standing up (its y axis is SAM 3D's up), turned to where it fits the hull best."""
    from scipy.spatial.transform import Rotation

    cH, AH, rH = pca_frame(hull_surface_pts)
    cM, AM, rM = pca_frame(mesh.samples)
    src = mesh.samples - mesh.pivot
    dst = hull_surface_pts
    cands = []
    for P in SIGNED_PERMUTATIONS:
        R = AH @ P @ AM.T
        s = rH / rM
        t = cH - s * R @ (cM - mesh.pivot)
        cands.append((chamfer(s * src @ R.T + t, dst), s, R, t))
    cands.sort(key=lambda c: c[0])
    refined = []
    for _, s, R, t in cands[: 2 * keep]:
        s, R, t = similarity_icp(src, dst, s, R, t)
        refined.append((chamfer(s * src @ R.T + t, dst), s, R, t))
    refined.sort(key=lambda c: c[0])
    lo, hi = dst.min(axis=0), dst.max(axis=0)
    s = float((hi[2] - lo[2]) / np.ptp(src[:, 1]))
    standing = []
    for yaw in np.arange(8) * math.pi / 4:
        R = Rotation.from_euler("z", yaw).as_matrix() @ np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
        P = s * src @ R.T
        t = (lo + hi) / 2 - (P.min(axis=0) + P.max(axis=0)) / 2
        standing.append((chamfer(P + t, dst), s, R, t))
    return [(np.concatenate([[math.log(s)], Rotation.from_matrix(R).as_rotvec(), t]), score)
            for score, s, R, t in refined[:keep] + [min(standing, key=lambda c: c[0])]]


# ------------------------------------------------------------------------------------------------------ checks

def silhouette_scores(views: list[View], V: np.ndarray, F: np.ndarray) -> dict:
    """Mask IoU and the mean outline distance (px, both ways) per view, and their means."""
    import cv2

    ious, dists = [], []
    k3 = np.ones((3, 3), np.uint8)
    for v in views:
        r = v.rasterize(V, F)
        inter, union = np.logical_and(r, v.mask).sum(), np.logical_or(r, v.mask).sum()
        ious.append(float(inter / max(union, 1)))
        dt_r = cv2.distanceTransform((~r).astype(np.uint8), cv2.DIST_L2, 5)
        e_r = r & ~cv2.erode(r.astype(np.uint8), k3).astype(bool)
        e_m = v.mask & ~cv2.erode(v.mask.astype(np.uint8), k3).astype(bool)
        if e_r.any() and e_m.any():
            dists.append(float((v.dt_out[e_r].mean() + dt_r[e_m].mean()) / 2))
    return {"views": len(views), "iou_mean": round(float(np.mean(ious)), 4) if ious else None,
            "iou_min": round(float(np.min(ious)), 4) if ious else None,
            "outline_px_mean": round(float(np.mean(dists)), 2) if dists else None}


def calipers(xy: np.ndarray) -> tuple[float, float]:
    """The footprint's longest extent (the farthest two points) and its narrowest width (rotating calipers): what a
    ruler laid across the object reads."""
    from scipy.spatial import ConvexHull
    from scipy.spatial.distance import pdist

    H = xy[ConvexHull(xy).vertices]
    longest = float(pdist(H).max())
    width = min(float(np.max(np.abs((H - H[i]) @ np.array([-(H[(i + 1) % len(H)] - H[i])[1],
                                                               (H[(i + 1) % len(H)] - H[i])[0]])))
                         / max(np.linalg.norm(H[(i + 1) % len(H)] - H[i]), 1e-12)) for i in range(len(H)))
    return longest, width


def upright_dimensions(V: np.ndarray, support_z: float) -> dict:
    """Height above the support, the footprint's longest extent and narrowest width, its centre (m)."""
    longest, width = calipers(V[:, :2])
    centre, _, _ = lidar_objects.fit_rectangle(V[:, :2])
    return {"height_m": round(float(V[:, 2].max() - support_z), 4),
            "footprint_m": [round(longest, 4), round(width, 4)],
            "footprint_centre_m": [round(float(c), 4) for c in centre]}


def dimension_errors(dims: dict, measured_mm) -> dict | None:
    """Fitted minus measured (mm): height, then the footprint's longer and shorter side."""
    if measured_mm is None:
        return None
    fit = [dims["height_m"] * 1000, dims["footprint_m"][0] * 1000, dims["footprint_m"][1] * 1000]
    m = [measured_mm[0], max(measured_mm[1:3]), min(measured_mm[1:3])]
    return {"measured_mm": m, "fitted_mm": [round(v, 1) for v in fit],
            "error_mm": [round(a - b, 1) for a, b in zip(fit, m)],
            "error_pct": [round(100 * (a - b) / b, 1) for a, b in zip(fit, m)]}


def overlay(data: Path, views: list[View], fits: dict, out: Path, k: int = 6):
    """Held-out frames with each fit's projected outline (mesh green, simple shape orange, turned profile blue, mask
    outline white)."""
    import cv2

    colours = {"mesh": (60, 220, 60), "simple": (0, 140, 255), "turned": (255, 200, 0)}
    tiles = []
    for v in spread(views, k):
        img = cv2.imread(str(data / v.file))
        if img is None:
            img = np.zeros((v.wh[1], v.wh[0], 3), np.uint8)
        img = cv2.resize(img, v.wh, interpolation=cv2.INTER_AREA)
        cs, _ = cv2.findContours(v.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, (255, 255, 255), 1)
        for key, (V, F) in fits.items():
            cs, _ = cv2.findContours(v.rasterize(V, F).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, cs, -1, colours[key], 2)
        tiles.append(img)
    if not tiles:
        return
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(out), np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]),
                [cv2.IMWRITE_JPEG_QUALITY, 88])


# ------------------------------------------------------------------------------------------------------- export

def load_sam3d(path: Path):
    """A SAM 3D Objects GLB: its scene (textures kept, for the export) and its geometry as one mesh."""
    import trimesh

    scene = trimesh.load(str(path), force="scene")
    geom = scene.to_geometry() if hasattr(scene, "to_geometry") else scene.dump(concatenate=True)
    return scene, np.asarray(geom.vertices, float), np.asarray(geom.faces, np.int64)


def export_mesh(scene, M_world: np.ndarray, com: np.ndarray, out_glb: Path):
    """The textured scene in metres, its origin at the centre of mass, axes the world's."""
    T = np.eye(4)
    T[:3, 3] = -com
    sc = scene.copy()
    sc.apply_transform(T @ M_world)
    sc.export(str(out_glb))


def write_pieces(pieces: list, path: Path):
    np.savez(path, points=np.concatenate(pieces).astype(np.float64),
             counts=np.array([len(p) for p in pieces], np.int64), rgb=np.tile((0.8, 0.5, 0.2), (len(pieces), 1)))


def lidar_points(data: Path, hull: np.ndarray, voxel: float, support_z: float, clearance: float):
    """The dataset's LiDAR returns inside the hull (grown by two voxels), above the support."""
    path = data / "lidar" / "sweeps.npz"
    if not path.exists():
        return None
    from scipy.spatial import cKDTree

    pts = np.load(path)["points"]
    lo, hi = hull.min(axis=0) - 0.05, hull.max(axis=0) + 0.05
    near = pts[((pts >= lo) & (pts <= hi)).all(axis=1)].astype(np.float64)
    if len(near) == 0:
        return np.zeros((0, 3))
    d, _ = cKDTree(hull).query(near)
    q = near[(d <= 2 * voxel) & (near[:, 2] > support_z + clearance)]
    if len(q) > 600:
        q = q[np.random.default_rng(0).choice(len(q), 600, replace=False)]
    return q


def seed_box(args, data: Path, on_board: bool) -> dict:
    if args.box:
        b = [float(v) for v in args.box.split(",")]
        return {"center": b[:3], "half": b[3:6]}
    if on_board:
        meta = json.loads((data / "meta.json").read_text())
        sq, (nx, ny) = meta["board"]["square_m"], meta["board"]["squares"]
        return {"center": [0.0, 0.0, 0.2], "half": [nx * sq / 2 + 0.1, ny * sq / 2 + 0.1, 0.2]}
    box = json.loads((data / "meta.json").read_text()).get("seed_box")  # phone_sfm.py's
    if box is None:
        raise SystemExit("--box is needed for a dataset of ingest.py")
    return box


def find_support(args, data: Path, box: dict, on_board: bool) -> float:
    if args.support_z is not None:
        return args.support_z
    sweeps = data / "lidar" / "sweeps.npz"
    if on_board or not sweeps.exists():
        return 0.0
    pts = np.load(sweeps)["points"]
    sel = lidar_objects.in_box(pts, box["center"], box["half"])
    found = lidar_objects.support_height(pts[sel].astype(np.float64), box["center"][2] - box["half"][2],
                                         box["center"][2] + box["half"][2])
    return 0.0 if found is None else found


def fit_simple(surf: np.ndarray, support_z: float, shape: str, cylinder_tol: float, views, Q):
    """objects.py's circle and rectangle fits to the hull's sides, then the refinement against the masks."""
    top = surf[:, 2].max()
    side = surf[(surf[:, 2] > support_z + 0.1 * (top - support_z)) & (surf[:, 2] < support_z + 0.9 * (top - support_z))]
    height = float(np.percentile(surf[:, 2], 99.5) - support_z)
    cc, radius, rms = lidar_objects.fit_circle(side[:, :2])
    rc, sides, yaw = lidar_objects.fit_rectangle(side[:, :2])
    if shape == "auto":
        shape = "cylinder" if rms < cylinder_tol * radius else "box"
    prim = PrimitiveFit(shape, support_z)
    x0 = ([math.log(radius), math.log(height), cc[0], cc[1]] if shape == "cylinder"
          else [math.log(sides[0]), math.log(sides[1]), math.log(height), rc[0], rc[1], yaw])
    x, cost, nfev = refine(prim, x0, views, None, Q)
    hull_fit = {"circle_rms_m": round(rms, 4), "radius_m": round(radius, 4),
                "rectangle_m": [round(sides[0], 4), round(sides[1], 4)], "height_m": round(height, 4)}
    return prim, x, cost, nfev, hull_fit


def fit_meshes(glbs: list, surf: np.ndarray, views, support_z: float, Q) -> list[dict]:
    """Each mesh's best fit with one scale (x_rigid), then with its proportions free as well (x)."""
    out = []
    for glb in glbs:
        scene, V, F = load_sam3d(glb)
        mesh = Mesh(V, F)
        model = MeshFit(mesh)
        fits = []
        for x_init, icp_chamfer in initial_poses(mesh, surf):
            x1, cost1, n1 = refine(model, x_init, views, support_z, Q)
            x, cost, n2 = refine(model, np.concatenate([x1, np.zeros(3)]), views, support_z, Q)
            fits.append({"glb": glb, "scene": scene, "mesh": mesh, "model": model, "x": x, "cost": cost,
                         "nfev": n1 + n2, "icp_chamfer_m": icp_chamfer, "x_rigid": x1, "cost_rigid": cost1})
        best = min(fits, key=lambda f: f["cost"])
        best["x_rigid"] = min(fits, key=lambda f: f["cost_rigid"])["x_rigid"]
        out.append(best)
    return out


def turned_hull(tf: TurnedFit, x, sections: int = 12, levels: int = 5) -> np.ndarray:
    """The turned profile's points to collide with: few enough (60) that no solver thins them out, the rings'
    polygons as wide as the circles on average."""
    z = np.concatenate([[0.0], np.linspace(0.12, 1.0, levels - 1)]) * (tf.LEVELS - 1)
    a = np.arange(sections) * 2 * math.pi / sections
    out = tf._place(x, np.repeat(z, sections), np.ones(levels * sections), np.tile(a, levels))
    axis = np.array([x[1], x[2]])
    grow = 2 / (1 + math.cos(math.pi / sections))
    out[:, :2] = axis + grow * (out[:, :2] - axis)
    return out


def turned_visual(args, K, size, frames, views, tf: TurnedFit, x):
    """The hollow, textured cup in the world (a closed trimesh), and the share of its texture the frames saw."""
    import object_turned as cup
    import trimesh
    from PIL import Image

    h = tf.height(x)
    path, info = cup.profile(tf.radii(x), h, args.wall_mm / 1000, args.floor_mm / 1000, closed=args.closed)
    base = np.array([x[1], x[2], tf.support_z])
    tex, seen = cup.bake(args.data, views, {f["file"]: f["sharpness"] for f in frames}, K, size, path, info, base, h)
    if args.white > 0:
        tex, gains = cup.white_balance(tex, args.white)
        print(f"white balance: gains {gains} in linear light")
    V, F, uv = cup.turn(path)
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(tex), metallicFactor=0.0,
                                                   roughnessFactor=0.5)
    tm = trimesh.Trimesh(V + base, F, process=False, visual=trimesh.visual.TextureVisuals(uv=uv, material=material))
    return tm, seen


def scale_source(data: Path) -> str:
    meta = json.loads((data / "meta.json").read_text())
    return meta["scale"]["source"] if "scale" in meta else "the dataset's poses"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", type=Path)
    ap.add_argument("name")
    ap.add_argument("--box", default=None, metavar="CX,CY,CZ,HX,HY,HZ",
                    help="the seed box (world, m): where the object is; default for a board capture: the board and "
                         "0.1 m around it, up to 0.4 m")
    ap.add_argument("--support-z", type=float, default=None,
                    help="the surface's height (m); default 0 on a board, else the LiDAR's surface in the box")
    ap.add_argument("--min-mask-score", type=float, default=0.0, help="leave out masks the segmenter scored lower")
    ap.add_argument("--voxel", type=float, default=0.002)
    ap.add_argument("--keep-frac", type=float, default=0.9)
    ap.add_argument("--min-views", type=int, default=5)
    ap.add_argument("--fit-side", type=int, default=960, help="working resolution: the long side (px)")
    ap.add_argument("--fit-views", type=int, default=24, help="training views the refinement uses")
    ap.add_argument("--shape", choices=("auto", "box", "cylinder"), default="auto", help="the simple shape")
    ap.add_argument("--cylinder-tol", type=float, default=0.12)
    ap.add_argument("--measured", default=None, metavar="H,L,W",
                    help="the ruler's dimensions (mm): height, longest extent across the top view, narrowest width")
    ap.add_argument("--mass", type=float, default=None, help="measured mass (kg); else --density times the volume")
    ap.add_argument("--mass-assumed", action="store_true", help="--mass is a guess, not a measurement (recorded)")
    ap.add_argument("--density", type=float, default=500.0)
    ap.add_argument("--friction", type=float, default=0.8)
    ap.add_argument("--grow", type=float, default=0.03, help="the removal box's margin (m)")
    ap.add_argument("--turned", action="store_true",
                    help="also fit a turned profile (a round object without a handle), textured from the frames; it is "
                         "exported when it fits the masks better than the SAM 3D meshes, or without any")
    ap.add_argument("--wall-mm", type=float, default=4.0, help="the turned cup's wall (an assumption: not measured)")
    ap.add_argument("--floor-mm", type=float, default=6.0, help="the turned cup's floor (an assumption)")
    ap.add_argument("--closed", action="store_true", help="the turned object is closed at the top, a bottle, not a cup")
    ap.add_argument("--white", type=float, default=0.0, metavar="REFLECTANCE",
                    help="white-balance the turned cup's texture: its brightest 2 %% are something white of this "
                         "reflectance (0.8 for glazed ceramic); 0 keeps the colours as filmed, room light and all")
    ap.add_argument("--physics", action="store_true", help="rest and tilt tests in MuJoCo (object_physics.py)")
    ap.add_argument("--coacd-threshold", type=float, default=0.05)
    args = ap.parse_args()
    t0 = time.time()

    import object_physics as phys

    K, size, frames, world = load_frames(args.data)
    views = load_views(args.data, args.name, frames, K, size, args.fit_side, args.min_mask_score)
    train = [v for v in views if v.split == "train"]
    test = [v for v in views if v.split == "test"]
    if len(train) < 6:
        raise SystemExit(f"{len(train)} training frames with a mask: too few")
    on_board = world.startswith("the board")
    box = seed_box(args, args.data, on_board)
    support_z = find_support(args, args.data, box, on_board)
    report = {"data": str(args.data), "name": args.name, "world": world, "seed_box": box,
              "support_z_m": round(support_z, 4),
              "views": {"with_mask": len(views), "train": len(train), "test": len(test),
                        "touching_border": sum(v.touches_border for v in views)}}

    hull = carve(train, box, support_z, args.voxel, args.keep_frac, args.min_views)
    report["hull"] = {k: hull[k] for k in ("voxel", "touches_seed_box", "extent_m", "volume_m3")}
    report["hull"]["voxels"] = len(hull["points"])
    Q = lidar_points(args.data, hull["points"], args.voxel, support_z, 0.01)
    report["lidar_points"] = None if Q is None else len(Q)
    fit_views = spread(train, args.fit_views)
    measured = [float(v) for v in args.measured.split(",")] if args.measured else None
    out = args.data / "objects" / args.name / "fit"
    out.mkdir(parents=True, exist_ok=True)

    prim, xp, cost_p, nfev_p, hull_fit = fit_simple(hull["surface"], support_z, args.shape, args.cylinder_tol,
                                                    fit_views, Q)
    size_p, centre_p, yaw_p = prim.params(xp)
    Vp, Fp = prim.vertices(xp), prim.F
    shape = prim.shape
    report["simple"] = {
        "shape": shape, "size_m": ([round(size_p[0], 4), round(size_p[2], 4)] if shape == "cylinder"
                                   else [round(float(v), 4) for v in size_p]),
        "position_m": [round(float(v), 4) for v in centre_p], "yaw_rad": round(yaw_p, 4), "from_hull": hull_fit,
        "train_cost": round(cost_p, 3), "nfev": nfev_p,
        "train": silhouette_scores(fit_views, Vp, Fp), "test": silhouette_scores(test, Vp, Fp),
        "dimensions": upright_dimensions(Vp, support_z)}
    report["simple"]["dimension_errors"] = dimension_errors(report["simple"]["dimensions"], measured)
    prim_mesh = prim.unit.copy()
    prim_mesh.apply_transform(prim.matrix(xp))
    shapes = {"simple": prim_mesh}
    fits_for_overlay = {"simple": (Vp, Fp)}

    glbs = sorted((args.data / "objects" / args.name / "sam3d").glob("*.glb"))
    report["mesh_candidates"] = []
    chosen = None
    for c in fit_meshes(glbs, hull["surface"], fit_views, support_z, Q):
        Vm = c["model"].vertices(c["x"])
        entry = {"glb": c["glb"].name, "scale": round(math.exp(c["x"][0]), 5),
                 "stretch": c["model"].stretch(c["x"]).round(4).tolist(), "train_cost": round(c["cost"], 3),
                 "nfev": c["nfev"],
                 "test_without_stretch": silhouette_scores(test, c["model"].vertices(c["x_rigid"]), c["mesh"].F),
                 "icp_chamfer_m": round(c["icp_chamfer_m"], 4),
                 "train": silhouette_scores(fit_views, Vm, c["mesh"].F),
                 "test": silhouette_scores(test, Vm, c["mesh"].F), "dimensions": upright_dimensions(Vm, support_z)}
        report["mesh_candidates"].append(entry)
        if chosen is None or c["cost"] < chosen[0]["cost"]:
            chosen = (c, entry)
    if chosen is not None:
        c, entry = chosen
        entry["dimension_errors"] = dimension_errors(entry["dimensions"], measured)
        report["mesh"] = entry
        M = c["model"].matrix(c["x"])
        world_mesh = c["mesh"].tm.copy()
        world_mesh.apply_transform(M)
        shapes["mesh"] = world_mesh
        fits_for_overlay["mesh"] = (c["model"].vertices(c["x"]), c["mesh"].F)
    turned = None
    if args.turned:
        tf, xt, cost_t, nfev_t = fit_turned(hull["surface"], support_z, fit_views)
        free, xf, _, _ = fit_turned(hull["surface"], support_z, fit_views, free_base=True)
        Vt = tf.vertices(xt)
        report["turned"] = {"height_m": round(tf.height(xt), 4), "radii_m": tf.radii(xt).round(4).tolist(),
                            "train_cost": round(cost_t, 3), "nfev": nfev_t,
                            # The base when the fit may move it: how far the masks put it from the support.
                            "base_off_support_mm": round(float(xf[3]) * 1000, 2),
                            "train": silhouette_scores(fit_views, Vt, tf.F), "test": silhouette_scores(test, Vt, tf.F),
                            "dimensions": upright_dimensions(Vt, support_z)}
        report["turned"]["dimension_errors"] = dimension_errors(report["turned"]["dimensions"], measured)
        fits_for_overlay["turned"] = (Vt, tf.F)
        if chosen is None or cost_t < chosen[0]["cost"]:
            turned = (tf, xt)
    overlay(args.data, test or fit_views, fits_for_overlay, out / "heldout.jpg")
    if turned is not None:
        import trimesh

        shapes.pop("mesh", None)
        shapes["turned"] = trimesh.Trimesh(turned[0].vertices(turned[1]), turned[0].F)

    report["physics"] = {}
    for key, tm_world in shapes.items():
        volume = phys.solid_volume(tm_world)
        mass = args.mass if args.mass is not None else args.density * volume
        com = phys.centre_of_mass(tm_world)
        if key == "turned":
            # The hollow cup's mass properties and, to collide, the profile's convex hull at a few levels: a solid cup,
            # so nothing goes inside it.
            visual, texture_seen = turned_visual(args, K, size, frames, train, *turned)
            com = np.asarray(visual.center_mass, float)
        pieces = ([np.asarray(tm_world.vertices, float) - com] if key == "simple"
                  else [turned_hull(*turned) - com] if key == "turned"
                  else phys.convex_pieces(tm_world, args.coacd_threshold, com))
        entry = {"volume_m3": round(volume, 7), "mass_kg": round(mass, 4),
                 "mass_source": (f"density {args.density}" if args.mass is None
                                 else "assumed" if args.mass_assumed else "measured"),
                 "pieces": len(pieces), "com_m": [round(float(v), 4) for v in com]}
        if args.physics:
            entry.update(phys.tests(pieces, com, mass, args.friction, support_z))
        report["physics"][key] = entry
        if key in ("mesh", "turned"):
            lo, hi = np.asarray(tm_world.bounds, float)
            origin = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (support_z + hi[2]) / 2])
            write_pieces([p + com - origin for p in pieces], out / "collision.npz")
            if key == "mesh":
                export_mesh(c["scene"], M, origin, out / "mesh.glb")
                solid, source = tm_world if tm_world.is_volume else tm_world.convex_hull, c["glb"].name
            else:
                solid, source = visual, ("turned profile, closed" if args.closed
                                         else f"turned profile, {args.wall_mm:g} mm wall (assumed)")
                entry["texture_seen"] = round(texture_seen, 3)
                visual.apply_translation(-origin)
                visual.export(str(out / "mesh.glb"))
            obj = {"name": args.name, "shape": "mesh", "visual": "mesh.glb", "collision": "collision.npz",
                   "size_m": [round(float(v), 5) for v in (hi[0] - lo[0], hi[1] - lo[1], hi[2] - support_z)],
                   "mass_kg": round(mass, 4), "mass_source": entry["mass_source"], "friction": args.friction,
                   # The body's frame: the world's axes, the origin at the middle of its bounds (mid-height).
                   "position_m": origin.round(5).tolist(), "com_m": (com - origin).round(5).tolist(),
                   "inertia_per_kg_m2": (np.asarray(solid.moment_inertia) / solid.volume).round(9).tolist(),
                   "support_z_m": round(support_z, 4), "scale_source": scale_source(args.data), "source": source}
            (out / "object.json").write_text(json.dumps(obj, indent=1))

    # The simple shape and the removal box, as objects.py writes them.
    objs_path = args.data / "objects" / "objects.json"
    objs = json.loads(objs_path.read_text()) if objs_path.exists() else {"free": []}
    free = {"name": args.name, "shape": shape, "size_m": report["simple"]["size_m"],
            "mass_kg": report["physics"]["simple"]["mass_kg"], "friction": args.friction,
            "position_m": report["simple"]["position_m"], "yaw_rad": report["simple"]["yaw_rad"]}
    objs["free"] = [o for o in objs.get("free", []) if o["name"] != args.name] + [free]
    objs_path.write_text(json.dumps(objs, indent=1))
    allV = np.concatenate([V for V, _ in fits_for_overlay.values()])
    lo, hi = allV.min(axis=0), allV.max(axis=0)
    rem_path = args.data / "objects" / "removal.json"
    rem = json.loads(rem_path.read_text()) if rem_path.exists() else {}
    rem[args.name] = [{"center": ((lo + hi) / 2).round(4).tolist(),
                       "half": ((hi - lo) / 2 + args.grow).round(4).tolist(), "yaw": 0.0}]
    rem_path.write_text(json.dumps(rem, indent=1))

    report["seconds"] = round(time.time() - t0, 1)
    (out / "report.json").write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps(report, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
