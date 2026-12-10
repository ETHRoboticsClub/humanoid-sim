"""Real2Sim B3: how a fitted object rests and moves, in MuJoCo at the 5 ms physics period: the brief's "how the
object rests and moves in a simple test scene", for the mesh and the simple shape alike.

The object is a free body of convex pieces (CoACD for a mesh; a primitive is one piece) on a plane at the support's
height, its mass spread evenly over the pieces' volume.

  rest  dropped 2 mm onto the plane from its fitted pose, 3 s: how far it moved (mm) and turned (deg) from the fit
        while it settled, and its speed at the end. A good fit rests where it was seen.
  tilt  from rest, gravity turned away from the plane's normal at 10 deg/s up to 60 deg, towards +x, +y, -x and -y:
        the tilt at which it first moved 5 mm, and whether it tipped (turned over 15 deg) or slid.
  static the same tilts worked out from the shape alone: it slides at atan(friction) (38.7 deg at 0.8) unless it tips
        first, at atan(d / h), d the distance from its centre of mass to the edge of its footprint on the surface
        (the points within 2 mm of it) towards the tilt, h the centre of mass's height.

The two differ where MuJoCo's contacts do: a mesh standing on a round base touches a plane at four points or fewer
(MuJoCo 4.1, plane or box, multiccd or not), so a 4 x 10 cm cylinder tips at 29.6 deg there instead of sliding at
38.7. "static" judges the fitted shape; "tilt" shows what the simulator does with it.

    python real2sim/object_physics.py   # a 6 x 6 x 12 cm block: tips towards x and y at about 26.6 deg
"""

from __future__ import annotations

import math

import numpy as np

PERIOD_S = 0.005  # every solver: 5 ms
G = 9.81
MIN_PIECE_M3 = 1e-9


def solid_volume(tm) -> float:
    """The mesh's volume when it is closed, else its convex hull's (m^3)."""
    if tm.is_watertight and tm.is_volume:
        return float(abs(tm.volume))
    return float(tm.convex_hull.volume)


def centre_of_mass(tm) -> np.ndarray:
    """The centre of mass of the mesh as a uniform solid (its convex hull's when it is not closed)."""
    if tm.is_watertight and tm.is_volume:
        return np.asarray(tm.center_mass, float)
    return np.asarray(tm.convex_hull.center_mass, float)


def convex_pieces(tm, threshold: float, origin: np.ndarray, max_pieces: int = 16) -> list[np.ndarray]:
    """CoACD's convex pieces of the mesh, each as its points relative to origin."""
    import coacd

    coacd.set_log_level("error")
    parts = coacd.run_coacd(coacd.Mesh(np.asarray(tm.vertices, float), np.asarray(tm.faces, np.int64)),
                            threshold=threshold, max_convex_hull=max_pieces)
    return [np.asarray(v, float) - origin for v, _ in parts]


def hull_volume(P: np.ndarray) -> float:
    from scipy.spatial import ConvexHull

    try:
        return float(ConvexHull(P).volume)
    except Exception:  # noqa: BLE001 - flat or degenerate
        return 0.0


def model_xml(pieces: list[np.ndarray], mass: float, friction: float, support_z: float, start: np.ndarray) -> str:
    vols = [hull_volume(p) for p in pieces]
    keep = [(p, v) for p, v in zip(pieces, vols) if v > MIN_PIECE_M3]
    if not keep:
        raise ValueError("no piece has a volume")
    density = mass / sum(v for _, v in keep)
    meshes = "".join(f'<mesh name="p{i}" vertex="{" ".join(f"{c:.6f}" for c in p.ravel())}"/>'
                     for i, (p, _) in enumerate(keep))
    geoms = "".join(f'<geom type="mesh" mesh="p{i}" density="{density:.3f}" friction="{friction} 0.005 0.0001"/>'
                    for i in range(len(keep)))
    return f"""<mujoco><compiler boundmass="1e-6" boundinertia="1e-10"/>
<option timestep="{PERIOD_S}" integrator="implicitfast"/><asset>{meshes}</asset><worldbody>
<geom type="plane" size="0 0 1" pos="0 0 {support_z}" friction="{friction} 0.005 0.0001"/>
<body name="obj" pos="{start[0]} {start[1]} {start[2]}"><freejoint/>{geoms}</body></worldbody></mujoco>"""


def static_tilt(pieces: list[np.ndarray], friction: float, base_mm: float = 2.0) -> list[dict]:
    """Tip and slide angles from the shape alone (pieces relative to the centre of mass, standing as fitted)."""
    from scipy.spatial import ConvexHull

    P = np.concatenate(pieces)
    zmin = P[:, 2].min()
    base = P[P[:, 2] <= zmin + base_mm / 1000.0, :2]
    h = -zmin
    slide = math.degrees(math.atan(friction))
    try:
        hull = ConvexHull(base)
    except Exception:  # noqa: BLE001 - a point or a line: it tips at once
        hull = None
    out = []
    for phi in (0, 90, 180, 270):
        u = np.array([math.cos(math.radians(phi)), math.sin(math.radians(phi))])
        if hull is None:
            d = 0.0
        else:
            n, b = hull.equations[:, :2], hull.equations[:, 2]
            towards = n @ u > 1e-12
            d = float(np.min(-b[towards] / (n[towards] @ u))) if towards.any() else 0.0
        tip = math.degrees(math.atan2(max(d, 0.0), h))
        out.append({"towards_deg": phi, "tips_at_deg": round(tip, 1), "slides_at_deg": round(slide, 1),
                    "mode": "tips" if tip < slide else "slides", "edge_mm": round(d * 1000, 1)})
    return out


def angle_deg(q0, q1) -> float:
    return math.degrees(2 * math.acos(min(1.0, abs(float(np.dot(q0, q1))))))


def tests(pieces: list[np.ndarray], com: np.ndarray, mass: float, friction: float, support_z: float,
          drop_m: float = 0.002, rest_s: float = 3.0, tilt_rate_deg_s: float = 10.0, tilt_max_deg: float = 60.0,
          move_m: float = 0.005, tip_deg: float = 15.0) -> dict:
    import mujoco

    m = mujoco.MjModel.from_xml_string(model_xml(pieces, mass, friction, support_z, com + [0, 0, drop_m]))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    q_fit = d.qpos[3:7].copy()
    for _ in range(round(rest_s / PERIOD_S)):
        mujoco.mj_step(m, d)
    moved = d.qpos[:3] - com
    rest = {"moved_mm": round(float(np.linalg.norm(moved[:2])) * 1000, 2),
            "sank_mm": round(float(-moved[2]) * 1000, 2), "turned_deg": round(angle_deg(q_fit, d.qpos[3:7]), 2),
            "speed_mm_s": round(float(np.linalg.norm(d.qvel[:3])) * 1000, 3), "mass_kg": round(float(m.body_mass[1]), 4)}
    settled_q, settled_v = d.qpos.copy(), d.qvel.copy()
    tilt = []
    for phi in (0, 90, 180, 270):
        d.qpos[:], d.qvel[:] = settled_q, settled_v
        mujoco.mj_forward(m, d)
        moved_at, mode = None, "stays"
        n = round(tilt_max_deg / tilt_rate_deg_s / PERIOD_S)
        for k in range(n):
            a = math.radians(tilt_rate_deg_s * k * PERIOD_S)
            p = math.radians(phi)
            m.opt.gravity[:] = (G * math.sin(a) * math.cos(p), G * math.sin(a) * math.sin(p), -G * math.cos(a))
            mujoco.mj_step(m, d)
            if moved_at is None and np.linalg.norm(d.qpos[:2] - settled_q[:2]) > move_m:
                moved_at = round(math.degrees(a), 1)
            if moved_at is not None and angle_deg(settled_q[3:7], d.qpos[3:7]) > tip_deg:
                mode = "tips"
                break
        if moved_at is not None and mode != "tips":
            mode = "slides"
        tilt.append({"towards_deg": phi, "moves_at_deg": moved_at, "mode": mode})
        m.opt.gravity[:] = (0, 0, -G)
    return {"rest": rest, "tilt": tilt, "static": static_tilt(pieces, friction)}


if __name__ == "__main__":
    import json

    block = np.array([[x, y, z] for x in (-0.03, 0.03) for y in (-0.03, 0.03) for z in (-0.06, 0.06)])
    print(json.dumps(tests([block], np.array([0, 0, 0.06]), 0.2, 0.8, 0.0)))
