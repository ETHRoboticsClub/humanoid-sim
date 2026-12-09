"""Real2Sim B4: a fitted object (object_fit.py's fit/object.json, mesh.glb, collision.npz) as the files humanoid-sim
spawns: NAME.usdc with its texture (world/mesh_object.py) and prop.json, what the table station needs to stand it on
the table (sim/station.py, build_station.py --object).

    uv run --no-project --python 3.12 --with numpy --with scipy --with trimesh --with pillow --with usd-core \\
        python real2sim/object_usd.py DATA/objects/mug/fit --out DIR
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
    """The mesh's vertices, faces, texture coordinates and base colour image (the last two None without a texture)."""
    import trimesh

    tm = trimesh.load(str(path), force="mesh", process=False)
    uv = getattr(tm.visual, "uv", None)
    material = getattr(tm.visual, "material", None)
    image = getattr(material, "baseColorTexture", None) or getattr(material, "image", None)
    if uv is None or image is None:
        return np.asarray(tm.vertices), np.asarray(tm.faces), None, None
    return np.asarray(tm.vertices), np.asarray(tm.faces), np.asarray(uv), image.convert("RGB")


def main() -> int:
    from humanoid_sim.world.mesh_object import write_mesh_object

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("fit", type=Path, help="DATA/objects/NAME/fit")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    obj = json.loads((args.fit / "object.json").read_text())
    V, F, uv, image = load_glb(args.fit / obj["visual"])
    with np.load(args.fit / obj["collision"]) as f:
        pieces = np.split(f["points"], np.cumsum(f["counts"])[:-1])
    args.out.mkdir(parents=True, exist_ok=True)
    usd = args.out / f"{obj['name']}.usdc"
    with tempfile.TemporaryDirectory() as tmp:
        texture = None
        if image is not None:
            texture = Path(tmp) / "texture.png"
            image.save(texture)
        write_mesh_object(usd, vertices=V, faces=F, uv=uv, texture=texture, pieces=pieces, com_m=obj["com_m"],
                          inertia_per_kg_m2=np.array(obj["inertia_per_kg_m2"]))
    prop = {k: obj[k] for k in ("name", "size_m", "mass_kg", "mass_source", "friction", "scale_source", "source")}
    prop["usd"] = usd.name
    (args.out / "prop.json").write_text(json.dumps(prop, indent=1) + "\n")
    print(json.dumps({**prop, "faces": len(F), "pieces": len(pieces), "files": sorted(p.name for p in args.out.iterdir())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
