"""Checks of the real2sim steps on synthetic data (no recording needed):

    uv run --no-project --python 3.12 --with pytest --with numpy --with scipy --with opencv-python-headless \
        python -m pytest real2sim/test_real2sim.py -q
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ingest import Trajectory, deskew, fit_floor, matrix, voxel_centroids  # noqa: E402
from objects import fit_object  # noqa: E402


def test_fit_floor_levels_a_tilted_floor():
    rng = np.random.default_rng(0)
    xy = rng.uniform(-10, 10, (200_000, 2))
    tilt = math.radians(2.0)
    z = 0.3 + xy[:, 0] * math.tan(tilt) + rng.normal(0, 0.02, len(xy))
    furniture = np.column_stack([rng.uniform(-2, 2, (20_000, 2)), rng.uniform(0.4, 1.0, 20_000)])
    pts = np.vstack([np.column_stack([xy, z]), furniture])
    T, rep = fit_floor(pts)
    floor = np.column_stack([xy, z]) @ T[:3, :3].T + T[:3, 3]
    assert abs(rep["tilt_deg"] - 2.0) < 0.05
    assert abs(np.median(floor[:, 2])) < 0.005
    assert np.percentile(np.abs(floor[:, 2]), 95) < 0.05


def test_deskew_places_points_by_their_own_time():
    # The sensor moves 1 m/s along x; a point seen 0.1 s into the sweep at sensor (1, 0, 0) is at world x = 1.1.
    t = np.arange(0, 11) * 100_000_000
    T = np.array([matrix([k * 0.1, 0, 0], [0, 0, 0, 1]) for k in range(11)])
    traj = Trajectory(t, T)
    fields = {"x": np.array([1.0, 1.0], np.float32), "y": np.zeros(2, np.float32), "z": np.zeros(2, np.float32),
              "t": np.array([0.0, 0.1], np.float32)}
    world, origin = deskew(fields, 200_000_000, traj)
    assert np.allclose(world[:, 0], [1.2, 1.3], atol=1e-6)
    assert np.allclose(origin, [0.25, 0, 0], atol=1e-6)


def test_voxel_centroids_counts_and_means():
    pts = np.array([[0.001, 0.001, 0.001], [0.002, 0.002, 0.002], [0.5, 0.5, 0.5]], np.float32)
    cen, val, cnt = voxel_centroids(pts, np.array([1.0, 3.0, 5.0], np.float32), 0.03)
    order = np.argsort(cnt)
    assert cnt[order].tolist() == [1, 2]
    assert np.allclose(val[order], [5.0, 2.0])
    assert np.allclose(cen[order][1], [0.0015] * 3, atol=1e-6)


def _table_with(obj_pts, rng):
    top = np.column_stack([rng.uniform(-0.4, 0.4, (6000, 2)), 0.705 + rng.normal(0, 0.004, 6000)])
    return np.vstack([top, obj_pts])


def test_a_can_on_a_table_is_a_cylinder_of_its_size():
    rng = np.random.default_rng(1)
    ang = rng.uniform(-math.pi / 2, math.pi / 2, 3000)  # seen from one half only
    z = rng.uniform(0.705, 0.805, 3000)
    can = np.column_stack([0.1 + 0.033 * np.cos(ang), -0.05 + 0.033 * np.sin(ang), z]) + rng.normal(0, 0.002, (3000, 3))
    pts = _table_with(can, rng)
    origins = np.tile([1.0, 0.0, 1.2], (len(pts), 1))
    box = {"center": [0.1, -0.05, 0.76], "half": [0.1, 0.1, 0.1], "yaw": 0.0}
    fit = fit_object(pts, origins, box, "auto", 0.01, 0.15)
    assert fit["shape"] == "cylinder"
    assert abs(fit["size_m"][0] - 0.033) < 0.004
    assert abs(fit["size_m"][1] - 0.10) < 0.01
    assert abs(fit["support_height_m"] - 0.705) < 0.003
    assert np.allclose(fit["position_m"][:2], [0.1, -0.05], atol=0.005)


def test_a_block_on_a_table_is_a_box_of_its_size():
    rng = np.random.default_rng(2)
    n = 4000
    local = np.column_stack([rng.uniform(-0.05, 0.05, n), rng.uniform(-0.02, 0.02, n), rng.uniform(0.0, 0.04, n)])
    face = rng.integers(0, 3, n)  # put each point on a face: +x, +y or the top
    local[face == 0, 0] = 0.05
    local[face == 1, 1] = 0.02
    local[face == 2, 2] = 0.04
    yaw = 0.4
    R = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    block = local @ R.T + [0.0, 0.1, 0.705]
    block = np.vstack([block, (local * [-1, -1, 1]) @ R.T + [0.0, 0.1, 0.705]])  # and the opposite sides
    pts = _table_with(block, rng)
    origins = np.tile([1.0, 0.0, 1.2], (len(pts), 1))
    fit = fit_object(pts, origins, {"center": [0.0, 0.1, 0.73], "half": [0.12, 0.12, 0.08], "yaw": 0.0}, "auto",
                     0.01, 0.15)
    assert fit["shape"] == "box"
    sides = sorted(fit["size_m"][:2])
    assert abs(sides[0] - 0.04) < 0.006 and abs(sides[1] - 0.10) < 0.006
    assert abs(fit["size_m"][2] - 0.04) < 0.006
    assert abs(fit["support_height_m"] - 0.705) < 0.003
