"""Checks of the real2sim steps on synthetic data (no recording needed):

    uv run --no-project --python 3.12 --with pytest --with numpy --with scipy --with opencv-python-headless \
        --with trimesh --with pillow --with usd-core python -m pytest real2sim/test_real2sim.py -q
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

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


# -- a fitted object -----------------------------------------------------------------------------------------------

CUP_RADII = np.array([0.025, 0.031, 0.036, 0.039, 0.041, 0.042, 0.0425, 0.043, 0.043])
CUP_HEIGHT = 0.095


def _cup_views(n=16):
    """Silhouettes of a turned cup at (0.02, -0.01) on z = 0, from a ring of cameras at two heights."""
    import object_fit as fit

    model = fit.TurnedFit(0.0)
    x = np.concatenate([[math.log(CUP_HEIGHT), 0.02, -0.01, 0.0], np.log(CUP_RADII)])
    V = model.vertices(x)
    K, wh = np.array([[560.0, 0, 319.5], [0, 560.0, 239.5], [0, 0, 1.0]]), (640, 480)
    views = []
    for i in range(n):
        a, h = 2 * math.pi * i / n, (0.18, 0.4)[i % 2]
        eye = np.array([0.35 * math.cos(a), 0.35 * math.sin(a), h])
        z = np.array([0.0, 0.0, 0.04]) - eye
        z /= np.linalg.norm(z)
        right = np.cross(z, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = np.column_stack([right, np.cross(z, right), z]), eye
        frame = {"file": f"{i}.jpg", "split": "train", "T_world_camera": T.tolist()}
        blank = fit.View(frame, np.ones((wh[1], wh[0]), bool), K, wh)
        views.append(fit.View(frame, blank.rasterize(V, model.F), K, wh))
    return views


def test_a_turned_cup_is_recovered_from_its_silhouettes():
    import object_fit as fit

    views = _cup_views()
    hull = fit.carve(views, {"center": [0, 0, 0.1], "half": [0.12, 0.12, 0.1]}, 0.0, 0.003, 0.95, 5)
    model, x, _, _ = fit.fit_turned(hull["surface"], 0.0, views)
    assert abs(model.height(x) - CUP_HEIGHT) < 0.001
    assert np.abs(x[1:3] - [0.02, -0.01]).max() < 0.0007
    assert np.abs(model.radii(x) - CUP_RADII).max() < 0.0015
    # With its base free the fit finds the table where it is.
    _, free, _, _ = fit.fit_turned(hull["surface"], 0.0, views, free_base=True)
    assert abs(free[3]) < 0.001


def test_a_mesh_from_one_image_gets_its_proportions_from_the_other_views(tmp_path):
    import object_fit as fit
    import trimesh

    views = _cup_views()
    hull = fit.carve(views, {"center": [0, 0, 0.1], "half": [0.12, 0.12, 0.1]}, 0.0, 0.003, 0.95, 5)
    cup = fit.TurnedFit(0.0)
    V = cup.vertices(np.concatenate([[math.log(CUP_HEIGHT), 0.0, 0.0, 0.0], np.log(CUP_RADII)]))
    V = np.stack([1.15 * V[:, 0], V[:, 2], -1.15 * V[:, 1]], axis=1) * 10  # y up, no size, 15 % too wide
    trimesh.Trimesh(V, cup.F, process=False).export(tmp_path / "view.glb")
    (c,) = fit.fit_meshes([tmp_path / "view.glb"], hull["surface"], views, 0.0, None)
    sides = c["model"].stretch(c["x"])
    assert abs(sides[1] / math.sqrt(sides[0] * sides[2]) - 1.15) < 0.02
    size = np.ptp(c["model"].vertices(c["x"]), axis=0)
    assert np.abs(size - [0.086, 0.086, CUP_HEIGHT]).max() < 0.002
    assert fit.silhouette_scores(views, c["model"].vertices(c["x"]), c["mesh"].F)["iou_mean"] > 0.97


def test_a_mesh_with_coloured_vertices_is_thinned_and_gets_a_texture(tmp_path):
    import trimesh

    pytest.importorskip("xatlas")
    import object_usd

    ball = trimesh.creation.icosphere(subdivisions=5, radius=0.05)
    hollow = trimesh.creation.icosphere(subdivisions=2, radius=0.02)
    hollow.invert()
    tm = trimesh.util.concatenate([ball, hollow])
    red = tm.vertices[:, 2] > 0
    tm.visual = trimesh.visual.ColorVisuals(tm, vertex_colors=np.where(red[:, None], (200, 30, 30), (30, 30, 200)))
    tm.export(tmp_path / "mesh.glb")
    V, F, uv, image, rgb = object_usd.load_glb(tmp_path / "mesh.glb")
    assert uv is None and image is None and len(F) > 20000
    v, f, uv, image = object_usd.thin(V, F, rgb, 2000, 512)
    assert 1000 < len(f) <= 2000
    r = np.linalg.norm(v[f].mean(axis=1), axis=1)
    assert r.min() > 0.048 and r.max() < 0.051  # still the ball, without the hollow in it
    at = uv[f].mean(axis=1) * 512
    tex = np.asarray(image)[511 - at[:, 1].astype(int), at[:, 0].astype(int)]
    z = v[f].mean(axis=1)[:, 2]
    assert (tex[z > 0.003] == (200, 30, 30)).all() and (tex[z < -0.003] == (30, 30, 200)).all()


def test_the_hollow_cup_is_closed_and_has_its_walls_volume():
    import object_turned as cup
    import trimesh

    path, _ = cup.profile(CUP_RADII, CUP_HEIGHT, wall=0.004, floor=0.006)
    V, F, uv = cup.turn(path)
    tm = trimesh.Trimesh(V, F)
    tm.merge_vertices()
    assert tm.is_watertight and tm.is_winding_consistent and tm.volume > 0
    solid = np.trapezoid(math.pi * np.interp(np.linspace(0, 1, 500), np.linspace(0, 1, 9), CUP_RADII) ** 2,
                         np.linspace(0, CUP_HEIGHT, 500))
    assert 0.2 * solid < tm.volume < 0.35 * solid  # about 4 mm of a 40 mm radius, and the floor
    assert uv.min() >= 0 and uv.max() <= 1
    path, info = cup.profile(CUP_RADII, CUP_HEIGHT, wall=0.004, floor=0.006, closed=True)  # a bottle: all of it
    V, F, _ = cup.turn(path)
    tm = trimesh.Trimesh(V, F)
    tm.merge_vertices()
    assert tm.is_watertight and abs(tm.volume / solid - 1) < 0.01 and info["inside_from"] > len(path) - 2


def test_white_balance_takes_the_rooms_light_out_of_a_texture():
    from object_turned import white_balance

    tex = np.full((20, 20, 3), (90, 60, 30), np.uint8)  # something darker, under the same warm light
    tex[:2] = (200, 160, 120)  # the white glaze
    out, gains = white_balance(tex, 0.8)
    assert np.ptp(out[0, 0].astype(int)) <= 1 and abs(int(out[0, 0, 0]) - 231) <= 1  # grey, 0.8 in linear light
    assert gains[0] < gains[1] < gains[2]


# -- a room filmed by phone ------------------------------------------------------------------------------------------

def _filmed_table(out: Path, length=1.4, depth=0.8, height=0.74, scale=0.21):
    """phone_sfm.py's output for a white table on a dark floor before a wall, turned, shifted and without a size."""
    import cv2

    rng = np.random.default_rng(0)
    (out / "images").mkdir(parents=True)
    cam = {"width": 960, "height": 540, "fx": 700.0, "fy": 700.0, "cx": 479.5, "cy": 269.5}
    K = np.array([[700.0, 0, 479.5], [0, 700.0, 269.5], [0, 0, 1]])
    top = np.array([[x, y, height] for x, y in ((-depth, -length), (-depth, length), (depth, length), (depth, -length))])
    top[:, :2] /= 2
    side = np.stack([top[0], top[1], top[1] - [0, 0, 0.025], top[0] - [0, 0, 0.025]])  # the front, a shade darker
    turn = np.array([[math.cos(0.7), -math.sin(0.7), 0], [math.sin(0.7), math.cos(0.7), 0], [0, 0, 1]])
    frames = []
    for i, a in enumerate(np.linspace(-1.1, 1.1, 24)):
        eye = np.array([-1.9 * math.cos(a), 1.9 * math.sin(a), 1.6])
        z = np.array([0.0, 0.0, 0.6]) - eye
        z /= np.linalg.norm(z)
        right = np.cross(z, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = np.column_stack([right, np.cross(z, right), z]), eye
        img = np.full((540, 960, 3), 70, np.uint8)
        for quad, shade in ((side, 190), (top, 235)):
            q = (quad - eye) @ T[:3, :3] @ K.T
            cv2.fillConvexPoly(img, np.round(16 * q[:, :2] / q[:, 2:]).astype(np.int32), (shade,) * 3, cv2.LINE_AA, 4)
        cv2.imwrite(str(out / "images" / f"{i:06d}.jpg"), img)
        T[:3, :3] = turn @ T[:3, :3]
        T[:3, 3] = scale * turn @ T[:3, 3] + [0.3, -0.2, 0.05]
        frames.append({"file": f"images/{i:06d}.jpg", "split": "train", "T_world_camera": T.tolist()})
    on = rng.uniform(-0.5, 0.5, (400, 2)) * [depth, length]
    P = np.concatenate([
        np.column_stack([rng.uniform(-2, 0.45, 4000), rng.uniform(-2, 2, 4000), np.zeros(4000)]),
        np.column_stack([on, np.full(400, height)]),
        np.column_stack([np.full(6000, 0.45), rng.uniform(-2, 2, 6000), rng.uniform(0, 2, 6000)]),
        rng.uniform(-0.04, 0.04, (300, 3)) + [-0.1, -0.5, height + 0.06]])  # something on the table
    P = scale * P @ turn.T + [0.3, -0.2, 0.05]
    np.savez(out / "sparse.npz", points=P, rgb=np.full((len(P), 3), 128, np.uint8), track=np.full(len(P), 9))
    (out / "frames.json").write_text(json.dumps({"camera": cam, "frames": frames}))
    (out / "meta.json").write_text("{}")


def test_a_filmed_room_gets_its_frame_and_size_from_the_table(tmp_path, monkeypatch):
    import phone_room

    _filmed_table(tmp_path / "sfm")
    monkeypatch.setattr(sys, "argv", ["phone_room.py", str(tmp_path / "sfm"), "--out", str(tmp_path / "room"),
                                      "--table-length-mm", "1400"])
    assert phone_room.main() == 0
    room = json.loads((tmp_path / "room" / "room.json").read_text())
    assert np.abs(np.subtract(room["table"]["half_xy_m"], [0.4, 0.7])).max() < 0.004
    assert abs(room["table"]["top_m"] - 0.74) < 0.005
    assert abs(room["wall"]["offset_m"] - 0.45) < 0.006 and room["wall"]["normal_xy"][0] > 0.999
    (thing,) = room["things"]
    assert thing["on"] == "table" and np.abs(np.subtract(thing["middle_m"], [-0.1, -0.5, 0.8])).max() < 0.02
    eyes = np.array([np.array(f["T_world_camera"])[:3, 3]
                     for f in json.loads((tmp_path / "room" / "frames.json").read_text())["frames"]])
    assert np.abs(eyes[:, 2] - 1.6).max() < 0.02 and (eyes[:, 0] < 0).all()


def test_the_mask_prompt_reaches_the_table_below_the_points():
    sys.path.insert(0, str(Path(__file__).resolve().parent / "object_gen"))
    from segment_sam2 import down_to, silhouette

    lid = np.array([[0.0, 0.0, 0.96], [0.04, 0.0, 0.98], [0.0, 0.04, 1.0]])  # a bottle's lid; its plain body has none
    P = down_to(lid, 0.74)
    assert P[:, 2].min() == pytest.approx(0.74) and P[:, 2].max() == pytest.approx(1.0)
    assert {tuple(p) for p in P[:, :2]} == {tuple(p) for p in lid[:, :2]}
    inside = silhouette(np.array([[10.0, 10], [30, 10], [30, 50], [10, 50], [20, 30]]), 64, 64)
    assert inside[30, 20] and not inside[30, 40] and inside.sum() == pytest.approx(20 * 40, rel=0.1)


def test_an_object_is_cut_out_of_a_splat_and_the_table_closed():
    sys.path.insert(0, str(Path(__file__).resolve().parent / "splat"))
    from cut_object import colours, cut

    rng = np.random.default_rng(0)
    g = np.zeros(60000, dtype=[(k, "<f4") for k in ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity")])
    g["x"], g["y"], g["z"] = rng.uniform(-0.4, 0.4, 60000), rng.uniform(-0.7, 0.7, 60000), 0.74
    g["opacity"] = 3.0
    for k in ("f_dc_0", "f_dc_1", "f_dc_2"):
        g[k] = 1.4  # the white top
    g["f_dc_0"][np.hypot(g["x"], g["y"] + 0.3) < 0.1] = -1.0  # a coloured spot next to the object: not to be copied
    foot = np.hypot(g["x"], g["y"] + 0.5) < 0.04
    g["opacity"][foot] = -3.0  # what no frame saw
    left = g[:500].copy()
    left["x"], left["y"], left["z"] = 0.01, -0.5, rng.uniform(0.75, 1.0, 500)
    out, report = cut(np.concatenate([g, left]), (0.0, -0.5, 0.74), 0.04, 0.26,
                      {"center_xy_m": [0, 0], "half_xy_m": [0.4, 0.7]}, [(0.2, -0.5, 0.05)])
    assert not (out["z"] > 0.745).any() and report["dropped"] > 500
    under = np.hypot(out["x"], out["y"] + 0.5) < 0.04
    assert 0.8 < under.sum() / foot.sum() < 1.25 and (out["opacity"][under] > 0).all()
    assert (colours(out[under]) > 0.85).all()


def test_kits_picture_and_the_depth_composite_agree_where_the_splat_hides_the_mesh():
    """A mesh 1 m away, its lower quarter behind a splat 0.9 m away; Kit's picture right, then with the mesh drawn over."""
    sys.path.insert(0, str(Path(__file__).resolve().parent / "sim"))
    from composite import compare

    shape = (80, 120)
    rng = np.random.default_rng(0)
    mesh, splat = (rng.integers(lo, lo + 30, (*shape, 3)).astype(np.uint8) for lo in (20, 190))
    depth, splat_depth = np.full(shape, np.inf), np.full(shape, 2.0)
    depth[20:60, 30:90] = 1.0
    splat_depth[50:60] = 0.9
    full = np.where((depth < splat_depth)[..., None], mesh, splat)
    view = {"rgb_full": full, "rgb_mesh": mesh, "rgb_splat": splat, "depth_mesh": depth, "depth_prop": depth,
            "K": np.array([[100.0, 0, 60], [0, 100.0, 40], [0, 0, 1]]), "T_world_camera": np.eye(4)}
    report, composite, _ = compare(view, splat.astype(float), splat_depth, 30.0, 0.705)
    assert report["prop"]["agree"] == 1.0 and report["prop"]["hidden_by_splat_kit"] == 0.25
    assert np.abs(composite.astype(int) - full).max() <= 1
    view["rgb_full"] = np.where(np.isfinite(depth)[..., None], mesh, splat)
    report, _, _ = compare(view, splat.astype(float), splat_depth, 30.0, 0.705)
    assert report["prop"]["agree"] == 0.75 and report["prop"]["hidden_by_splat_kit"] == 0.0
