"""The G1's visual meshes as surface samples for render.py: points, normals, a material and a disc size per sample in
each body's frame, from the description's MJCF (what gen_mj.py simulates), so the renderer can draw the robot as small
flat Gaussians that sort with the splat's.

Materials as the lab unit looks (Unitree's photos of the G1 with Dex3-1 hands; the MJCF's two greys say nothing of it):
the Dex3-1 hands black (0), the anodised arm and body shells metallic grey (1), the joints' dark parts (2): the
MJCF's dark links (pelvis, hip pitch, ankle roll, head), the waist between pelvis and torso, and the wrist roll motor's
ribbed ring on the forearm. The wrist's pitch and yaw links, the clevises before the hand, are the arm's grey (v1-v3
drew them dark). What the camera sees (forearms, wrists, hands) is sampled four times denser than the rest.

    python vla/robot_points.py MJCF OUT.npz [--n 700000]
"""

from __future__ import annotations

import argparse

import numpy as np

HAND, METAL, DARK = 0, 1, 2
MATERIALS = ("hand", "metal", "dark")
DENSE = ("elbow", "wrist", "_hand_")  # the links the ZED sees up close


RING_X_M = 0.022  # the wrist roll link's motor ring: its faces this far along the forearm from the joint


def material(mesh: str, rgb: np.ndarray) -> int:
    if "_hand_" in mesh:
        return HAND
    if "waist" in mesh or rgb.mean() < 0.45:
        return DARK
    return METAL


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("mjcf")
    p.add_argument("out")
    p.add_argument("--n", type=int, default=700000)
    a = p.parse_args()
    import mujoco

    m = mujoco.MjModel.from_xml_path(a.mjcf)
    tris, owners, mats, dens = [], [], [], []
    for gi in range(m.ngeom):
        if m.geom_type[gi] != mujoco.mjtGeom.mjGEOM_MESH or (m.geom_contype[gi] or m.geom_conaffinity[gi]):
            continue  # visual meshes only
        mi = m.geom_dataid[gi]
        mesh = m.mesh(mi).name
        v = m.mesh_vert[m.mesh_vertadr[mi]:m.mesh_vertadr[mi] + m.mesh_vertnum[mi]]
        f = m.mesh_face[m.mesh_faceadr[mi]:m.mesh_faceadr[mi] + m.mesh_facenum[mi]]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[gi])
        v = v @ R.reshape(3, 3).T + m.geom_pos[gi]
        tris.append(v[f])
        owners.append(np.full(len(f), m.geom_bodyid[gi]))
        mat = m.geom_matid[gi]
        rgb = (m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[gi])[:3]
        face_mat = np.full(len(f), material(mesh, rgb), np.uint8)
        if "wrist_roll" in mesh:
            face_mat[v[f].mean(axis=1)[:, 0] < RING_X_M] = DARK
        mats.append(face_mat)
        dens.append(np.full(len(f), 4.0 if any(k in mesh for k in DENSE) else 1.0))
    T = np.concatenate(tris)
    own, mat, den = np.concatenate(owners), np.concatenate(mats), np.concatenate(dens)
    area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    rng = np.random.default_rng(0)
    w = area * den
    k = rng.choice(len(T), size=a.n, p=w / w.sum())
    u, v = rng.random(a.n), rng.random(a.n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    pts = T[k, 0] + u[:, None] * (T[k, 1] - T[k, 0]) + v[:, None] * (T[k, 2] - T[k, 0])
    nrm = np.cross(T[k, 1] - T[k, 0], T[k, 2] - T[k, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    names = [m.body(i).name for i in range(m.nbody)]
    # each sample's disc covers its share of the surface: samples per m2 = n * density / sum(area * density)
    spacing = np.sqrt(w.sum() / (a.n * den[k]))
    np.savez(a.out, points=pts.astype(np.float32), normals=nrm.astype(np.float32), material=mat[k],
             size=spacing.astype(np.float32), body=np.array([names[i] for i in own[k]]), materials=np.array(MATERIALS))
    print(len(pts), "samples over", len(set(own[k])), "bodies; area", round(float(area.sum()), 3), "m2; spacing",
          {f"{d:g}x": round(float(np.sqrt(w.sum() / (a.n * d))) * 1000, 2) for d in np.unique(den)}, "mm;",
          {MATERIALS[i]: int((mat[k] == i).sum()) for i in range(3)})


if __name__ == "__main__":
    main()
