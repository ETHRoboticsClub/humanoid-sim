"""Real2Sim B4: a fitted object (object_fit.py's fit/object.json, mesh.glb, collision.npz) as the files humanoid-sim
spawns: NAME.usdc with its texture (world/mesh_object.py) and prop.json, what the table station needs to stand it on
the table (sim/station.py, build_station.py --object).

A SAM 3D Objects mesh has about a million faces and a colour per vertex instead of a texture. It is thinned to --faces
and the vertices' colours are baked into a texture, which the thinned mesh's few vertices could not hold.

    uv run --no-project --python 3.12 --with numpy --with scipy --with trimesh --with pillow --with usd-core \\
        --with fast-simplification --with xatlas python real2sim/object_usd.py DATA/objects/mug/fit --out DIR
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def load_glb(path: Path):
    """The mesh's vertices, faces, texture coordinates and base colour image (the last two None without a texture), and
    its colour per vertex (None without one)."""
    import trimesh

    tm = trimesh.load(str(path), force="mesh", process=False)
    uv = getattr(tm.visual, "uv", None)
    material = getattr(tm.visual, "material", None)
    image = getattr(material, "baseColorTexture", None) or getattr(material, "image", None)
    if uv is None or image is None:
        rgb = np.asarray(tm.visual.vertex_colors)[:, :3] if tm.visual.kind == "vertex" else None
        return np.asarray(tm.vertices), np.asarray(tm.faces), None, None, rgb
    return np.asarray(tm.vertices), np.asarray(tm.faces), np.asarray(uv), image.convert("RGB"), None


def bake(V, F, uv, points, rgb, size: int) -> np.ndarray:
    """The texture [size, size, 3] of a mesh with the coordinates uv (v up): every texel takes the colour of the nearest
    of the coloured points, and the texels between the charts that of the nearest chart."""
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import cKDTree

    px = np.column_stack([uv[:, 0], 1 - uv[:, 1]]) * size - 0.5  # (column, row), texel centres at whole numbers
    where, texels = [], []
    for f in F:
        a, b, c = px[f]
        lo = np.maximum(np.floor(px[f].min(axis=0)).astype(int), 0)
        hi = np.minimum(np.ceil(px[f].max(axis=0)).astype(int), size - 1)
        det = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(det) < 1e-12 or (hi < lo).any():
            continue
        x, y = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
        x, y = x.ravel(), y.ravel()
        w1 = ((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / det
        w2 = ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) / det
        w = np.column_stack([1 - w1 - w2, w1, w2])
        inside = w.min(axis=1) >= -1e-6
        where.append(y[inside] * size + x[inside])
        texels.append(w[inside] @ V[f])
    where = np.concatenate(where)
    tex, seen = np.zeros((size * size, 3), np.uint8), np.zeros(size * size, bool)
    tex[where] = rgb[cKDTree(points).query(np.concatenate(texels), workers=-1)[1]]
    seen[where] = True
    row, col = distance_transform_edt(~seen.reshape(size, size), return_distances=False, return_indices=True)
    return tex.reshape(size, size, 3)[row, col]


def thin(V, F, rgb, faces: int, size: int):
    """The mesh with about ``faces`` faces, its texture coordinates and the vertices' colours as its texture. Hollows
    closed inside the material, of which SAM 3D leaves hundreds in a cup's wall, are dropped: no camera sees them."""
    import trimesh
    import xatlas
    from PIL import Image

    tm = trimesh.Trimesh(V, F, process=False)
    tm.merge_vertices(merge_tex=True, merge_norm=True)
    part = trimesh.graph.connected_component_labels(tm.face_adjacency, node_count=len(tm.faces))
    a, b, c = (tm.triangles - tm.bounds.mean(axis=0)).transpose(1, 0, 2)
    volume = np.bincount(part, np.einsum("ij,ij->i", a, np.cross(b, c)))  # negative: its faces look inwards
    if (volume > 0).any():
        tm.update_faces((volume >= 0)[part])
        tm.remove_unreferenced_vertices()
    if len(tm.faces) > faces:
        # Aggression 3, not the default 7, which turns 3 % of the faces over.
        tm = tm.simplify_quadric_decimation(face_count=faces, aggression=3)
    tm.update_faces(tm.nondegenerate_faces())
    used, f, uv = xatlas.parametrize(np.asarray(tm.vertices, np.float32), np.asarray(tm.faces, np.uint32))
    v, f, uv = np.asarray(tm.vertices)[used], f.astype(np.int64), np.asarray(uv, float)
    return v, f, uv, Image.fromarray(bake(v, f, uv, V, rgb, size))


def main() -> int:
    from object_turned import white_balance
    from PIL import Image

    from humanoid_sim.world.mesh_object import write_mesh_object

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("fit", type=Path, help="DATA/objects/NAME/fit")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--faces", type=int, default=20000, help="thin a mesh with coloured vertices to this many")
    ap.add_argument("--texture-px", type=int, default=2048, help="the side of the texture baked from them")
    ap.add_argument("--white", type=float, default=0.0, metavar="REFLECTANCE",
                    help="white-balance the texture, as object_fit.py's --white does a turned cup's (which then needs it "
                         "no more): its brightest 2 %% are something white of this reflectance")
    args = ap.parse_args()
    obj = json.loads((args.fit / "object.json").read_text())
    V, F, uv, image, rgb = load_glb(args.fit / obj["visual"])
    if rgb is not None:
        V, F, uv, image = thin(V, F, rgb, args.faces, args.texture_px)
    with np.load(args.fit / obj["collision"]) as f:
        pieces = np.split(f["points"], np.cumsum(f["counts"])[:-1])
    args.out.mkdir(parents=True, exist_ok=True)
    usd = args.out / f"{obj['name']}.usdc"
    if image is not None and args.white > 0:
        tex, gains = white_balance(np.asarray(image), args.white)
        image = Image.fromarray(tex)
        print(f"white balance: gains {gains} in linear light")
    with tempfile.TemporaryDirectory() as tmp:
        texture = None
        if image is not None:
            texture = Path(tmp) / "texture.png"
            image.save(texture)
        write_mesh_object(usd, vertices=V, faces=F, uv=uv, texture=texture, pieces=pieces, com_m=obj["com_m"],
                          inertia_per_kg_m2=np.array(obj["inertia_per_kg_m2"]))
    prop = {k: obj[k] for k in ("name", "size_m", "mass_kg", "mass_source", "friction", "position_m", "scale_source",
                                 "source")}
    prop["usd"] = usd.name
    (args.out / "prop.json").write_text(json.dumps(prop, indent=1) + "\n")
    print(json.dumps({**prop, "faces": len(F), "pieces": len(pieces), "files": sorted(p.name for p in args.out.iterdir())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
