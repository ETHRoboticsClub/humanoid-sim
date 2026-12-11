"""The scene vla/gen_mj.py builds, from the filmed room (real2sim phone_room.py's room.json, the thermos fit, and points
of each object cut from the room's splat): assets/scene.json and each object's convex collision pieces in its own frame
(origin at the middle of its foot, on the table; z up).

    python vla/make_assets.py --room ROOM_DIR --objs OBJS.npz --out vla/assets
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def rect(pts2: np.ndarray, grow: float = 0.0) -> np.ndarray:
    import cv2

    r = cv2.minAreaRect(pts2.astype(np.float32))
    return cv2.boxPoints((r[0], (r[1][0] + grow, r[1][1] + grow), r[2])).astype(float)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--room", type=Path, required=True)
    p.add_argument("--objs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    room = json.loads((a.room / "room" / "room.json").read_text())
    top = room["table"]["top_m"]
    points = dict(np.load(a.objs))
    objects = {}

    def save(name, pieces, origin, frame_origin=None, **kw):
        """``pieces`` in ``frame_origin``'s frame (the room's when None) to the object's own: origin at the middle of its
        foot (filmed there: ``origin``, room frame)."""
        shift = origin if frame_origin is None else frame_origin
        local = [np.asarray(q, float) - shift for q in pieces]
        np.savez(a.out / f"{name}_collision.npz", points=np.concatenate(local), counts=[len(q) for q in local])
        objects[name] = dict(filmed_origin_m=np.round(origin, 4).tolist(), base_above_top_m=0.0, **kw)

    # the thermos: the fitted collision (object_fit.py: about its centre), its foot's middle on the table
    th = json.loads((a.room / "objects/thermos/fit/object.json").read_text())
    c = np.load(a.room / "objects/thermos/fit/collision.npz")
    pts = np.split(c["points"], np.cumsum(c["counts"])[:-1])
    save("thermos", pts, np.array([th["position_m"][0], th["position_m"][1], top]),
         frame_origin=np.array([0.0, 0.0, -(th["position_m"][2] - top)]), mass_kg=0.5, mass_range_kg=[0.35, 0.65],
         friction=0.8, friction_range=[0.6, 1.0], height_m=th["size_m"][2], radius_m=th["size_m"][0] / 2)
    # the basket: a floor slab and four walls between the foot's and the rim's rectangles, from its splat points
    B = points["basket"]
    h = B[:, 2] - top
    foot, rim = rect(B[(h > 0.004) & (h < 0.03), :2]), rect(B[h > 0.185, :2])
    rim = rim[[int(np.argmin(np.linalg.norm(rim - q, axis=1))) for q in foot]]
    height = float(np.percentile(h, 99.5))
    centre = np.r_[foot.mean(0), top]
    def shrink(q, d):
        return q.mean(0) + (q - q.mean(0)) * (1 - d / np.linalg.norm(q[0] - q[2]) * 2.8)

    def lift(q, z):
        return np.c_[q, np.full(len(q), z)]

    f1, r1 = shrink(foot, 0.008), shrink(rim, 0.012)
    pieces = [np.r_[lift(foot, top), lift(foot, top + 0.007)]]
    for i in range(4):
        j = (i + 1) % 4
        pieces.append(np.r_[lift(foot[[i, j]], top), lift(f1[[i, j]], top), lift(rim[[i, j]], top + height),
                            lift(r1[[i, j]], top + height)])
    e = rim[1] - rim[0]
    save("basket", pieces, centre, mass_kg=0.7, mass_range_kg=[0.6, 0.8], friction=0.7, friction_range=[0.5, 0.9],
         rim_m=float(height), foot_corners_local=(foot - centre[:2]).round(4).tolist(),
         rim_corners_local=(rim - centre[:2]).round(4).tolist(), yaw_rad=float(np.arctan2(e[1], e[0])))
    # the glue stick, lying: a box along its axis
    G = points["glue"]
    G = G[(G[:, 2] > top - 0.004) & (G[:, 2] < np.percentile(G[:, 2], 97))]
    m = np.median(G[:, :2], 0)
    u, s, vt = np.linalg.svd(G[:, :2] - m, full_matrices=False)
    ax = vt[0]
    t = (G[:, :2] - m) @ ax
    lo, hi = np.percentile(t, [2, 98])
    r = 0.012
    corners = [np.r_[m + ax * x + np.array([-ax[1], ax[0]]) * y, z] for x in (lo, hi) for y in (-r, r) for z in (top, top + 2 * r)]
    save("glue", [np.array(corners)], np.r_[m + ax * (lo + hi) / 2, top], mass_kg=0.04, mass_range_kg=[0.025, 0.06],
         friction=0.6, friction_range=[0.4, 0.8], length_m=float(hi - lo), radius_m=r, axis_yaw_rad=float(np.arctan2(ax[1], ax[0])))
    # where the robot stands (room frame): pelvis 0.30 m from the table's near edge (x = -half), facing +x
    hx, hy = room["table"]["half_xy_m"]
    edge = room["table"]["center_xy_m"][0] - hx
    pick_pelvis = [edge - 0.30, objects["thermos"]["filmed_origin_m"][1] + 0.12]  # the thermos about where it was filmed
    push_pelvis = [edge - 0.30, 0.20]
    cfg = dict(
        table=room["table"], wall=room["wall"], objects=objects,
        stance=dict(heading_rad=0.0, x_m=0.04, y_m=0.04, yaw_deg=5.0),
        tasks=dict(
            pick=dict(pelvis_xy_m=pick_pelvis, objects=dict(
                thermos=dict(xy_m=[pick_pelvis[0] + 0.50, pick_pelvis[1] - 0.12], jitter_m=[0.03, 0.04]),
                basket=dict(xy_m=[pick_pelvis[0] + 0.60, pick_pelvis[1] + 0.14], jitter_m=[0.02, 0.03],
                            yaw_rad=0.0, yaw_jitter_deg=8.0))),
            push=dict(pelvis_xy_m=push_pelvis, objects=dict(
                glue=dict(xy_m=[push_pelvis[0] + 0.47, push_pelvis[1] - 0.10], jitter_m=[0.025, 0.03],
                          yaw_rad=0.0, yaw_jitter_deg=25.0)))),
        scale_source=room["scale"]["source"])
    (a.out / "scene.json").write_text(json.dumps(cfg, indent=1) + "\n")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("filmed_origin_m", "rim_m", "length_m", "yaw_rad")}
                      for k, v in objects.items()}, indent=1), "\npick pelvis", np.round(pick_pelvis, 3), "push pelvis", push_pelvis)


if __name__ == "__main__":
    main()
