"""A free object with its own shape: a USD file holding a textured mesh to look at and convex pieces to collide with.

``world/objects.py`` spawns such a file as a free body (``shape: "mesh"``). :func:`write_mesh_object` writes one from
arrays, for example of an object fitted to a capture (``real2sim/object_usd.py``):

* ``/Object``: the body (``UsdPhysics`` rigid body and mass APIs), its origin at the middle of the object's bounds, as
  a primitive's is. The centre of mass and the inertia are authored for a mass of 1 kg; the spawner scales them to
  the object's mass.
* ``/Object/visual``: the mesh, with smooth normals and a ``UsdPreviewSurface`` textured by an image next to the file.
* ``/Object/collision/hull_0000`` ...: the convex pieces, with the collision API and the ``convexHull`` approximation,
  purpose ``guide``: the solver collides with them and no camera sees them.

pxr, SciPy and Isaac Lab are imported lazily.
"""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from humanoid_sim.world.hulls import hull_triangles

ROOT = "/Object"
VISUAL = f"{ROOT}/visual"
COLLISION = f"{ROOT}/collision"
MATERIAL = f"{ROOT}/Looks/material"
SUFFIXES = (".usd", ".usda", ".usdc")


def smooth_normals(vertices: np.ndarray, faces: np.ndarray, crease_deg: float = 50.0) -> np.ndarray:
    """A normal per face corner ``[F, 3, 3]``: the area-weighted mean of the faces at its position that are turned less
    than ``crease_deg`` from its own face (vertices doubled along a texture seam count as one)."""
    _, where = np.unique(np.round(vertices, 7), axis=0, return_inverse=True)
    where = where.reshape(-1)[faces]
    area = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
    unit = area / np.maximum(np.linalg.norm(area, axis=1, keepdims=True), 1e-18)
    order = np.argsort(where.ravel(), kind="stable")
    face_of = np.repeat(np.arange(len(faces)), 3)[order]
    starts = np.flatnonzero(np.diff(where.ravel()[order], prepend=-1))
    out = np.zeros((len(faces) * 3, 3))
    limit = np.cos(np.radians(crease_deg))
    for a, b in zip(starts, np.append(starts[1:], len(order))):
        f = face_of[a:b]
        out[order[a:b]] = (unit[f] @ unit[f].T > limit) @ area[f]
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-18)
    return out.reshape(-1, 3, 3)


def write_mesh_object(out: str | Path, *, vertices: np.ndarray, faces: np.ndarray, pieces: Sequence[np.ndarray],
                      com_m: Sequence[float], inertia_per_kg_m2: np.ndarray, uv: np.ndarray | None = None,
                      texture: str | Path | None = None, rgb: Sequence[float] = (0.7, 0.7, 0.7),
                      roughness: float = 0.5) -> Path:
    """Write an object file at ``out``, in metres, z up, every array in the body's frame.

    ``vertices`` ``[V, 3]`` and ``faces`` ``[F, 3]`` are the mesh to look at, with ``uv`` ``[V, 2]`` (v up) and the image
    ``texture`` (copied next to ``out``), or one colour ``rgb``; ``pieces`` the convex pieces' points ``[k, 3]`` each;
    ``com_m`` the centre of mass and ``inertia_per_kg_m2`` ``[3, 3]`` the inertia about it divided by the mass."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    out = Path(out)
    if out.suffix not in SUFFIXES:
        raise ValueError(f"{out}: an object file is USD, one of {SUFFIXES}")
    if (uv is None) != (texture is None):
        raise ValueError("a texture needs texture coordinates, and the coordinates a texture")
    vertices, faces = np.asarray(vertices, np.float64), np.asarray(faces, np.int64)
    inertia = np.asarray(inertia_per_kg_m2, np.float64)
    moments, axes = np.linalg.eigh((inertia + inertia.T) / 2)
    if not (moments > 0).all() or moments[2] > moments[0] + moments[1] + 1e-9:
        raise ValueError(f"inertia per kg {inertia.tolist()} is not a rigid body's")
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1
    if not len(pieces):
        raise ValueError("an object needs at least one convex piece")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.GetRootLayer().documentation = "A humanoid-sim object (src/humanoid_sim/world/mesh_object.py)"
    root = UsdGeom.Xform.Define(stage, ROOT).GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root)
    mass = UsdPhysics.MassAPI.Apply(root)
    mass.CreateMassAttr(1.0)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, com_m)))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, moments)))
    q = Gf.Matrix3d(*map(float, axes.T.ravel())).ExtractRotation().GetQuat()  # Gf's matrices act on row vectors
    mass.CreatePrincipalAxesAttr(Gf.Quatf(q))

    mesh = UsdGeom.Mesh.Define(stage, VISUAL)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.astype(np.int32).ravel()))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(smooth_normals(vertices, faces).reshape(-1, 3).astype(np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    mesh.CreateExtentAttr([Gf.Vec3f(*map(float, vertices.min(axis=0))), Gf.Vec3f(*map(float, vertices.max(axis=0)))])
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*map(float, rgb))])

    material = UsdShade.Material.Define(stage, MATERIAL)
    shader = UsdShade.Shader.Define(stage, f"{MATERIAL}/surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    colour = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    if texture is None:
        colour.Set(Gf.Vec3f(*map(float, rgb)))
    else:
        image = out.with_name(f"{out.stem}_texture{Path(texture).suffix}")
        if image.resolve() != Path(texture).resolve():
            shutil.copyfile(texture, image)
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set(Vt.Vec2fArray.FromNumpy(np.asarray(uv, np.float32)))
        reader = UsdShade.Shader.Define(stage, f"{MATERIAL}/st")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        sampler = UsdShade.Shader.Define(stage, f"{MATERIAL}/texture")
        sampler.CreateIdAttr("UsdUVTexture")
        sampler.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(f"./{image.name}"))
        sampler.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        for wrap in ("wrapS", "wrapT"):
            sampler.CreateInput(wrap, Sdf.ValueTypeNames.Token).Set("clamp")
        sampler.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.CreateOutput("result", Sdf.ValueTypeNames.Float2))
        colour.ConnectToSource(sampler.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    material.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    UsdGeom.Xform.Define(stage, COLLISION)
    for i, piece in enumerate(pieces):
        piece = np.asarray(piece, np.float64)
        tris = hull_triangles(piece)
        used, flat = np.unique(tris, return_inverse=True)
        hull = UsdGeom.Mesh.Define(stage, f"{COLLISION}/hull_{i:04d}")
        hull.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(piece[used].astype(np.float32)))
        hull.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(tris), 3, np.int32)))
        hull.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(flat.reshape(-1).astype(np.int32)))
        hull.CreateSubdivisionSchemeAttr("none")
        hull.CreatePurposeAttr("guide")
        UsdPhysics.CollisionAPI.Apply(hull.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(hull.GetPrim()).CreateApproximationAttr("convexHull")
    stage.GetRootLayer().Save()
    return out


def colliders(root) -> list:
    """The collision prims under the spawned object's prim."""
    from pxr import Usd, UsdPhysics

    return [p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.CollisionAPI)]


def set_mass(root, mass_kg: float) -> None:
    """Give a referenced object its mass, the file's inertia (for 1 kg) scaled with it."""
    from pxr import UsdPhysics

    api = UsdPhysics.MassAPI(root)
    per_kg = api.GetDiagonalInertiaAttr().Get() / api.GetMassAttr().Get()
    api.GetMassAttr().Set(float(mass_kg))
    api.GetDiagonalInertiaAttr().Set(per_kg * float(mass_kg))


def _spawn(prim_path: str, cfg, translation=None, orientation=None, **kwargs):
    import isaaclab.sim as sim_utils
    from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg

    stage = sim_utils.get_current_stage()
    root = sim_utils.create_prim(prim_path, "Xform", usd_path=cfg.file, translation=translation,
                                 orientation=orientation, stage=stage)
    set_mass(root, cfg.mass_kg)
    material = f"{prim_path}/PhysicsMaterial"
    sim_utils.spawn_rigid_body_material(material, RigidBodyMaterialBaseCfg(
        static_friction=cfg.friction, dynamic_friction=cfg.friction, restitution=0.0))
    for prim in colliders(root):
        sim_utils.bind_physics_material(prim.GetPath(), material, stage=stage)
    return root


def spawn_mesh_object(prim_path: str, cfg, translation=None, orientation=None, **kwargs):
    """Isaac Lab spawner of :func:`mesh_object_cfg`: the file referenced at ``prim_path`` (in every env it matches), with
    the object's mass and friction."""
    import isaaclab.sim as sim_utils

    return sim_utils.clone(_spawn)(prim_path, cfg, translation, orientation, **kwargs)


def mesh_object_cfg(file: str | Path, mass_kg: float, friction: float):
    """The object file as an Isaac Lab spawner config of a rigid object."""
    from collections.abc import Callable
    from dataclasses import MISSING

    from isaaclab.sim import SpawnerCfg
    from isaaclab.utils import configclass

    @configclass
    class MeshObjectCfg(SpawnerCfg):
        func: Callable = spawn_mesh_object
        file: str = MISSING
        mass_kg: float = MISSING
        friction: float = MISSING

    return MeshObjectCfg(file=str(Path(file).resolve()), mass_kg=float(mass_kg), friction=float(friction))
