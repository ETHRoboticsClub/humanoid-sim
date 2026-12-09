"""A free object with its own shape (``world/mesh_object.py``): the file it is written to, and how an objects file names
it. CPU only; how Newton and Kit take the file is checked at the table station (``real2sim/sim``)."""

import json

import numpy as np
import pytest

from humanoid_sim.world.mesh_object import (
    COLLISION,
    ROOT,
    VISUAL,
    set_mass,
    smooth_normals,
    write_mesh_object,
)
from humanoid_sim.world.objects import FreeObject, WorldObjects

pytest.importorskip("pxr")
pytest.importorskip("scipy")

HALF = np.array([0.02, 0.03, 0.05])
CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * HALF
FACES = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                  [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
INERTIA = np.diag([(HALF[1] ** 2 + HALF[2] ** 2), (HALF[0] ** 2 + HALF[2] ** 2), (HALF[0] ** 2 + HALF[1] ** 2)]) / 3


def _write(path, **kwargs):
    return write_mesh_object(path, **{**dict(vertices=CORNERS, faces=FACES, pieces=[CORNERS], com_m=(0, 0, -0.01),
                                             inertia_per_kg_m2=INERTIA), **kwargs})


def test_the_file_has_one_body_with_the_objects_mass_properties_and_unseen_colliders(tmp_path):
    from pxr import Usd, UsdGeom, UsdPhysics

    turn = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    stage = Usd.Stage.Open(str(_write(tmp_path / "block.usda", inertia_per_kg_m2=turn @ INERTIA @ turn.T)))
    root = stage.GetDefaultPrim()
    assert str(root.GetPath()) == ROOT and root.HasAPI(UsdPhysics.RigidBodyAPI)
    set_mass(root, 0.3)
    mass = UsdPhysics.MassAPI(root)
    assert mass.GetMassAttr().Get() == pytest.approx(0.3)
    assert mass.GetCenterOfMassAttr().Get()[2] == pytest.approx(-0.01)
    q = mass.GetPrincipalAxesAttr().Get()
    w, v = q.GetReal(), np.array(q.GetImaginary())
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    Rq = np.eye(3) + 2 * w * K + 2 * K @ K
    back = Rq @ np.diag(np.array(mass.GetDiagonalInertiaAttr().Get())) @ Rq.T
    np.testing.assert_allclose(back, 0.3 * turn @ INERTIA @ turn.T, atol=1e-9)
    hull = stage.GetPrimAtPath(f"{COLLISION}/hull_0000")
    assert hull.HasAPI(UsdPhysics.CollisionAPI) and UsdGeom.Imageable(hull).GetPurposeAttr().Get() == "guide"
    assert UsdPhysics.MeshCollisionAPI(hull).GetApproximationAttr().Get() == "convexHull"
    assert not stage.GetPrimAtPath(VISUAL).HasAPI(UsdPhysics.CollisionAPI)


def test_a_texture_is_copied_next_to_the_file_and_needs_coordinates(tmp_path):
    from pxr import Usd, UsdShade

    image = tmp_path / "colours.png"
    image.write_bytes(b"not read here")
    out = _write(tmp_path / "out" / "block.usda", uv=np.zeros((8, 2)), texture=image)
    assert (out.parent / "block_texture.png").read_bytes() == b"not read here"
    stage = Usd.Stage.Open(str(out))
    sampler = UsdShade.Shader(stage.GetPrimAtPath(f"{ROOT}/Looks/material/texture"))
    assert sampler.GetInput("file").Get().path == "./block_texture.png"
    with pytest.raises(ValueError, match="coordinates"):
        _write(tmp_path / "b.usda", texture=image)


def test_impossible_bodies_are_refused(tmp_path):
    with pytest.raises(ValueError, match="rigid body"):
        _write(tmp_path / "b.usda", inertia_per_kg_m2=np.diag([1.0, 1.0, 5.0]))
    with pytest.raises(ValueError, match="piece"):
        _write(tmp_path / "b.usda", pieces=[])
    with pytest.raises(ValueError, match="USD"):
        _write(tmp_path / "b.obj")


def test_normals_stay_sharp_at_a_blocks_edges():
    n = smooth_normals(CORNERS, FACES)
    face = np.cross(CORNERS[FACES[:, 1]] - CORNERS[FACES[:, 0]], CORNERS[FACES[:, 2]] - CORNERS[FACES[:, 0]])
    face /= np.linalg.norm(face, axis=1, keepdims=True)
    np.testing.assert_allclose(n, np.repeat(face[:, None], 3, axis=1), atol=1e-12)


def test_an_objects_file_names_the_mesh_relative_to_itself(tmp_path):
    usd = _write(tmp_path / "block.usda")
    entry = {"name": "block", "shape": "mesh", "size": (2 * HALF).tolist(), "usd": "block.usda", "mass_kg": 0.3,
             "friction": 0.8, "position_m": [0, 0, 0.05]}
    (tmp_path / "objects.json").write_text(json.dumps({"free": [entry]}))
    objects = WorldObjects.load(tmp_path / "objects.json")
    assert objects.free[0].usd == str(usd.resolve())
    assert objects.describe()["free"][0]["usd"] == str(usd.resolve())
    (tmp_path / "objects.json").write_text(json.dumps({"free": [{**entry, "usd": "gone.usda"}]}))
    with pytest.raises(ValueError, match="no file"):
        WorldObjects.load(tmp_path / "objects.json")
    with pytest.raises(ValueError, match="go together"):
        FreeObject("b", "mesh", (1, 1, 1), 1.0, 0.5, (0, 0, 0.5))
    with pytest.raises(ValueError, match="go together"):
        FreeObject("b", "box", (1, 1, 1), 1.0, 0.5, (0, 0, 0.5), usd="block.usda")
